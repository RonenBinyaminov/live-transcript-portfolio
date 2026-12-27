"""Cut one track's live audio into utterances, for transcription one utterance at a time.

Each track (me = the microphone, client = what the PC plays) is fed 16 kHz mono float32 chunks with the wall time they
arrived. A VAD over the pending buffer finds speech; an utterance is cut when its speech is followed by `min_silence`
seconds of silence, or when it reaches `max_speech` seconds (a long turn), or when the track
went quiet: WASAPI loopback delivers no packets while nothing plays, so silence can also mean "no audio arrived".

Pure logic: the VAD is injected (faster-whisper's Silero in the service, a fake one in the tests).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

SR = 16000
Vad = Callable[[np.ndarray], list[dict]]  # audio -> [{"start": sample, "end": sample}, ...]


@dataclass
class Utterance:
    side: str
    t0: float      # seconds on the recording clock (since the session started)
    t1: float
    w0: float      # epoch seconds
    w1: float
    audio: np.ndarray
    # seconds of VAD speech inside the line, its pauses and pads left out (the line's own
    # language detection counts only on enough speech). 0 when not measured.
    speech: float = 0.0


@dataclass
class VadEvent:
    side: str
    state: str     # start | stop
    t: float
    w: float


@dataclass
class Segmenter:
    side: str
    vad: Vad
    started_w: float                 # wall time of the session start (recording clock 0)
    min_silence: float = 0.6
    max_speech: float = 10.0
    min_piece: float = 2.0           # a long turn is never cut into a piece shorter than this
    pad: float = 0.15
    idle_gap: float = 0.8            # no audio for this long counts as silence
    quiet_keep: float = 1.0          # with no speech pending, only this much recent audio is kept (the VAD reruns on it)
    # a fragment of less than `short_line` seconds of speech is cut only after `short_silence` seconds of silence, so a
    # short pause inside a sentence does not make a line of its own (0: off)
    short_line: float = 0.0
    short_silence: float = 0.0
    buf: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    buf_w0: float | None = None      # wall time of the buffer's first sample
    last_arrival: float | None = None
    in_speech: bool = False

    def feed(self, chunk: np.ndarray, arrived_w: float) -> None:
        """A chunk that arrived at `arrived_w` (its last sample is about then)."""
        if len(chunk) == 0:
            return
        if self.buf_w0 is None or len(self.buf) == 0:
            self.buf_w0 = arrived_w - len(chunk) / SR
        else:
            # a gap in delivery (loopback while nothing played): pad with silence so the clock stays true
            expected_end = self.buf_w0 + len(self.buf) / SR
            gap = arrived_w - len(chunk) / SR - expected_end
            if gap > 0.05:
                self.buf = np.concatenate([self.buf, np.zeros(int(gap * SR), dtype=np.float32)])
        self.buf = np.concatenate([self.buf, chunk.astype(np.float32, copy=False)])
        self.last_arrival = arrived_w

    def poll(self, now_w: float) -> tuple[list[Utterance], list[VadEvent]]:
        """Cut what is ready. Call a few times a second."""
        utts: list[Utterance] = []
        events: list[VadEvent] = []
        if self.buf_w0 is None or len(self.buf) == 0:
            return utts, events
        idle = self.last_arrival is not None and now_w - self.last_arrival >= self.idle_gap
        # the buffer as it stands, plus the silence that the idle time stands for
        audio = self.buf
        if idle:
            # a margin over the silence that cuts: the VAD works in 32 ms windows and may count the last one as speech
            silence = max(self.min_silence, self.short_silence)
            audio = np.concatenate([audio, np.zeros(int((silence + 0.25) * SR), dtype=np.float32)])
        speech = self.vad(audio)
        if not speech:
            if self.in_speech:
                self.in_speech = False
                events.append(VadEvent(self.side, "stop", self._t(len(self.buf)), self._w(len(self.buf))))
            self._drop_before(max(0, len(self.buf) - int(self.quiet_keep * SR)))
            return utts, events
        if not self.in_speech:
            self.in_speech = True
            s0 = speech[0]["start"]
            events.append(VadEvent(self.side, "start", self._t(s0), self._w(s0)))
        start = speech[0]["start"]
        end = speech[-1]["end"]
        trailing = (len(audio) - end) / SR
        cut_start = max(0, start - int(self.pad * SR))
        is_short = (end - start) / SR < self.short_line
        if trailing >= (max(self.min_silence, self.short_silence) if is_short else self.min_silence):
            cut_end = min(len(self.buf), end + int(self.pad * SR))
            self._emit(utts, cut_start, cut_end, speech)
            self.in_speech = False
            events.append(VadEvent(self.side, "stop", self._t(end), self._w(end)))
            self._drop_before(cut_end)
        elif (end - start) / SR >= self.max_speech:
            # a long turn: cut at the last pause the VAD saw (300 ms+) inside the first max_speech seconds, after at
            # least min_piece of speech; with no such pause, at max_speech. The rest stays for the next piece.
            limit = start + int(self.max_speech * SR)
            pauses = [s["end"] for s in speech[:-1] if s["end"] <= limit and s["end"] - start >= self.min_piece * SR]
            cut_end = min(len(self.buf), pauses[-1] if pauses else limit)
            self._emit(utts, cut_start, cut_end, speech)
            self._drop_before(cut_end)
        return utts, events

    def _emit(self, utts: list[Utterance], a: int, b: int, speech: list[dict]) -> None:
        if b > a:
            spoken = sum(max(0, min(s["end"], b) - max(s["start"], a)) for s in speech) / SR
            utts.append(Utterance(self.side, self._t(a), self._t(b), self._w(a), self._w(b), self.buf[a:b].copy(),
                                  round(spoken, 3)))

    def flush(self, now_w: float) -> tuple[list[Utterance], list[VadEvent]]:
        """At the end of the session: whatever speech is pending."""
        self.last_arrival = now_w - self.idle_gap
        return self.poll(now_w)

    # ----- clock helpers
    def _w(self, sample: int) -> float:
        return (self.buf_w0 or 0.0) + sample / SR

    def _t(self, sample: int) -> float:
        return round(self._w(sample) - self.started_w, 3)

    def _drop_before(self, sample: int) -> None:
        if sample <= 0:
            return
        self.buf = self.buf[sample:]
        self.buf_w0 = (self.buf_w0 or 0.0) + sample / SR
