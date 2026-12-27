"""Live audio from the default WASAPI devices: the microphone (side "me") and the loopback of the default output
(side "client": what the PC plays, the other side of the call). PyAudioWPatch, a PyAudio fork with WASAPI loopback.

The PortAudio callback only queues the raw bytes with their arrival time; conversion to 16 kHz mono happens in the
service's loop. Nothing is written to disk here.
Limit: the loopback is the whole output device, so anything else playing during a call is heard too (a per-process
capture of the call app is a later step, see the stage 4 research).
No microphone (over RDP before the mic was redirected, WASAPI's defaultInputDevice was -1 and
Start captions failed with OSError -9996): with no usable input device (none set, none listed, or its stream does not
open) only the other side is recorded, `has_mic` is False and `mic_missing` says why in a word, never a device name.
No loopback (nothing to hear the other side from) fails the start with NoAudio, whose text the status shows.
"""
from __future__ import annotations

import queue
import re
import time

import numpy as np

SR = 16000


class Resampler:
    """Device rate and channels -> 16 kHz mono float32, block by block with state.
    Integer ratios (48 kHz, 32 kHz) use a windowed-sinc low-pass and decimation, other rates linear interpolation."""

    def __init__(self, rate: int, channels: int) -> None:
        self.rate, self.channels = int(rate), max(1, int(channels))
        self.step = self.rate // SR if self.rate % SR == 0 else 0
        if self.step:
            taps = 15 * self.step + 1
            cutoff = 0.9 / self.step                      # of the input Nyquist
            k = np.arange(taps) - (taps - 1) / 2
            h = np.sinc(cutoff * k) * cutoff * np.hamming(taps)
            self.h = (h / h.sum()).astype(np.float32)
            self.tail = np.zeros(taps - 1, dtype=np.float32)
            self.skip = 0                                 # input samples to skip before the next kept one
        else:
            self.pos = 0.0                                # position of the next output sample, in input samples
            self.last = np.zeros(1, dtype=np.float32)

    def __call__(self, raw: bytes) -> np.ndarray:
        x = np.frombuffer(raw, dtype=np.float32)
        if self.channels > 1:
            x = x[: len(x) - len(x) % self.channels].reshape(-1, self.channels).mean(axis=1)
        x = x.astype(np.float32, copy=False)
        if len(x) == 0:
            return x
        if self.step:
            y = np.convolve(np.concatenate([self.tail, x]), self.h, mode="valid")  # one value per input sample
            self.tail = np.concatenate([self.tail, x])[-(len(self.h) - 1):]
            out = y[self.skip::self.step]
            self.skip = (self.skip - len(x)) % self.step
            return out.astype(np.float32, copy=False)
        src = np.concatenate([self.last, x])               # src[0] is the previous block's last sample
        ratio = self.rate / SR
        # self.pos is in x's coordinates (x[0] = 0), src index = x index + 1; keep points inside the data
        idx = np.arange(self.pos + 1.0, len(src) - 1 + 1e-9, ratio)
        out = np.interp(idx, np.arange(len(src)), src).astype(np.float32)
        self.pos = (idx[-1] - 1 + ratio - len(x)) if len(idx) else self.pos - len(x)
        self.last = src[-1:]
        return out


def _product(name: str) -> str:
    """The device part of a Windows endpoint name: "Headset (Zone Vibe 100)" -> "zone vibe 100"."""
    m = re.search(r"\(([^()]*(?:\([^()]*\)[^()]*)*)\)\s*$", name.replace(" [Loopback]", ""))
    return m.group(1).strip().lower() if m else ""


def pick_input(inputs: list[dict], default_in: dict, default_out: dict) -> dict:
    """The microphone to record as "me": the one on the same device as the default output when there is one (a
    headset's own mic: a live test recorded the laptop mic array while a Zone Vibe 100 headset was in use,
    whose mic Windows lists as "Headset (Zone Vibe 100)"), else the default input."""
    product = _product(default_out.get("name", ""))
    if product:
        for dev in inputs:
            if _product(dev.get("name", "")) == product:
                return dev
    return default_in


class NoAudio(OSError):
    """Nothing to record the other side from: the start fails, and this text is the status error (no device name)."""


def _device(pa_, index) -> dict | None:
    """The device at `index`, None for no index (WASAPI says -1 when none is set) or one PortAudio cannot describe."""
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        return None
    try:
        return pa_.get_device_info_by_index(index)
    except (OSError, ValueError):
        return None


class Capture:
    """Two input streams, or the loopback alone when no microphone can be used; chunks land in `self.queue` as (side,
    raw bytes, arrival epoch). `has_mic` says whether side "me" records, `mic_missing` why not ("" when it does)."""

    def __init__(self) -> None:
        self.queue: queue.Queue = queue.Queue()
        self.devices: dict[str, dict] = {}
        self.resamplers: dict[str, Resampler] = {}
        self.has_mic = False
        self.mic_missing = ""
        self._pa = None
        self._streams = []

    def start(self) -> None:
        import pyaudiowpatch as pa

        self._pa = pa.PyAudio()
        try:
            self._start(pa)
        except BaseException:
            self.stop()  # a failed start leaves no stream open
            raise

    def _start(self, pa) -> None:
        wasapi = self._pa.get_host_api_info_by_type(pa.paWASAPI)
        default_in = _device(self._pa, wasapi.get("defaultInputDevice"))
        default_out = _device(self._pa, wasapi.get("defaultOutputDevice"))
        inputs = [d for d in (_device(self._pa, i) for i in range(self._pa.get_device_count())) if d is not None
                  and d["hostApi"] == wasapi["index"] and d["maxInputChannels"] > 0 and not d.get("isLoopbackDevice")]
        mic = pick_input(inputs, default_in, default_out or {}) if inputs or default_in else None
        if mic is not None and not mic.get("maxInputChannels"):
            mic = None
        try:
            loop = self._pa.get_default_wasapi_loopback() if default_out is not None else None
        except (OSError, LookupError, ValueError, KeyError):
            loop = None
        if loop is None:
            raise NoAudio("no speakers to record the other side" if mic else "no microphone and no speakers to record")
        self._open(pa, "client", loop)
        self.mic_missing = "no input device"
        if mic is not None:
            try:
                self._open(pa, "me", mic)
                self.has_mic, self.mic_missing = True, ""
            except OSError as exc:  # listed but not usable (in use, unplugged meanwhile): the other side records on
                self.devices.pop("me", None)
                self.resamplers.pop("me", None)
                self.mic_missing = type(exc).__name__

    def _open(self, pa, side: str, dev: dict) -> None:
        rate, ch = int(dev["defaultSampleRate"]), int(dev["maxInputChannels"]) or 1
        self.devices[side] = {"name": dev["name"], "rate": rate, "channels": ch}
        self.resamplers[side] = Resampler(rate, ch)

        def callback(data, frames, info, status, side=side):
            self.queue.put((side, data, time.time()))
            return (None, pa.paContinue)

        stream = self._pa.open(format=pa.paFloat32, channels=ch, rate=rate, input=True,
                               input_device_index=dev["index"], frames_per_buffer=rate // 10,
                               stream_callback=callback)
        self._streams.append(stream)
        stream.start_stream()

    def stop(self) -> None:
        for s in self._streams:
            try:
                s.stop_stream()
                s.close()
            except Exception:
                pass
        self._streams = []
        if self._pa is not None:
            self._pa.terminate()
            self._pa = None
