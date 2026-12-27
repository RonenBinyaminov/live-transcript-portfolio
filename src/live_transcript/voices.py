"""Tell the other side's voices apart: each client utterance gets "Speaker 1", "Speaker 2", ... for the call.

Data flow, all in this process's memory (audio and embeddings never touch the disk): a client utterance's 16 kHz mono
float32 audio -> Kaldi log mel filterbank features in numpy (`fbank`, the features pyannote feeds the wespeaker ResNet)
-> the wespeaker ResNet34 as ONNX on the CPU (`Embedder`, a unit-norm 256-d voice embedding) -> online clustering by
cosine similarity, one centroid per voice (`Clusters`) -> the line's speaker number. `VoiceSplit` runs the embedding on
a thread of its own, so it overlaps the transcription of the same utterance, and waits at most `EMBED_WAIT_S` for it:
a failed or late embedding keeps the previous speaker, so a line is never held back by its voice. While a late one
still holds the thread, later lines do not wait at all. The thread is a daemon: an embedding that hangs never keeps
a stopped service alive (and its service.lock held) at exit.
"""
from __future__ import annotations

import logging
import os
import queue
import threading
from concurrent.futures import Future
from pathlib import Path
from typing import Protocol

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SR = 16000
VOICE_MODEL = Path(os.environ.get("LIVE_TRANSCRIPT_VOICE_MODEL", PROJECT_ROOT / "models" / "wespeaker-resnet34-LM.onnx"))
# an utterance joins the closest voice when its cosine similarity is at least this. 0.25 merged two
# clear voices of a test recording, and 0.35 merged two different voices of the README's demo call, whose similarity was
# 0.36. 0.45 was the best or as good on both test recordings. Above 0.50 both fall apart.
JOIN_SIM = 0.45
MIN_VOICE_S = 1.0    # a shorter utterance carries too little voice to embed: it takes the previous speaker
MAX_SPEAKERS = 8     # music or a hold tone on the loopback must not open voices without end
ORT_THREADS = 2      # leave the CPU to the capture and the VAD
EMBED_WAIT_S = 2.0   # the longest a line waits for its voice
log = logging.getLogger("live")

# Kaldi fbank as pyannote's wespeaker runs it (torchaudio.compliance.kaldi.fbank, hparams checked in Task 1)
_FRAME = 400         # 25 ms
_SHIFT = 160         # 10 ms
_NFFT = 512          # the frame zero-padded to a power of two
_MELS = 80
_LOW_HZ, _HIGH_HZ = 20.0, SR / 2   # kaldi's low_freq default, high_freq 0 means the Nyquist
_PREEMPH = 0.97
_SCALE = 1 << 15     # pyannote scales the waveform to the int16 range before kaldi.fbank
_EPS = float(np.finfo(np.float32).eps)  # kaldi's floor before the log
_INPUT, _OUTPUT = "feats", "embs"


def _mel(hz: np.ndarray | float) -> np.ndarray:
    return 1127.0 * np.log(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_banks() -> np.ndarray:
    """Kaldi's triangular mel filters over the first 256 FFT bins, [80, 256] (get_mel_banks with no VTLN warp)."""
    lo, hi = _mel(_LOW_HZ), _mel(_HIGH_HZ)
    delta = (hi - lo) / (_MELS + 1)  # num_bins + 1: the end bins spread out past both cutoffs
    b = np.arange(_MELS, dtype=np.float64)[:, None]
    left, center, right = lo + b * delta, lo + (b + 1.0) * delta, lo + (b + 2.0) * delta
    mel = _mel(SR / _NFFT * np.arange(_NFFT // 2))[None, :]
    up = (mel - left) / (center - left)
    down = (right - mel) / (right - center)
    return np.maximum(0.0, np.minimum(up, down))


_WINDOW = np.hamming(_FRAME)  # symmetric, 0.54 - 0.46 cos(2 pi n / (N - 1)), as torch.hamming_window(periodic=False)
_BANKS = _mel_banks()


def fbank(audio: np.ndarray) -> np.ndarray:
    """Log mel filterbank features, float32 [frames, 80], with the mean over frames subtracted (pyannote's centering).

    Raises ValueError under one frame (400 samples)."""
    x = np.asarray(audio, dtype=np.float64).ravel() * _SCALE
    if len(x) < _FRAME:
        raise ValueError(f"{len(x)} samples, one frame needs {_FRAME}")
    # snip_edges: only frames that fit whole, 1 + (n - 400) // 160 of them
    frames = np.lib.stride_tricks.sliding_window_view(x, _FRAME)[::_SHIFT]
    frames = frames - frames.mean(axis=1, keepdims=True)  # DC offset, per frame
    # pre-emphasis inside each frame, the first sample against itself (kaldi's replicate pad)
    frames = frames - _PREEMPH * np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    power = np.abs(np.fft.rfft(frames * _WINDOW, n=_NFFT)) ** 2
    mel = power[:, :_NFFT // 2] @ _BANKS.T  # the Nyquist bin has no filter weight in kaldi
    feats = np.log(np.maximum(mel, _EPS))
    return (feats - feats.mean(axis=0)).astype(np.float32)


class Embedder:
    """The wespeaker ResNet34 as an ONNX session on the CPU."""

    def __init__(self, model_path: Path, threads: int = ORT_THREADS) -> None:
        import onnxruntime as ort  # only the service needs it, the rest of the package and its tests do not

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        # idle pool threads block instead of spinning: the capture and the VAD need that CPU between utterances
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._flat_logged = False

    def embed(self, audio: np.ndarray) -> np.ndarray | None:
        """The unit-norm float32 [256] voice embedding, None under MIN_VOICE_S of audio or when it has no direction."""
        if len(audio) < MIN_VOICE_S * SR:
            return None
        emb = self._session.run([_OUTPUT], {_INPUT: fbank(audio)[None]})[0][0].astype(np.float32)
        norm = float(np.linalg.norm(emb))
        if not np.isfinite(norm) or norm == 0.0:  # no direction: a NaN centroid would swallow every later voice
            if not self._flat_logged:  # once: a broken model would otherwise write it for every line
                log.warning("voice embedding without a direction: such lines go without a voice")
                self._flat_logged = True
            return None
        return emb / np.float32(norm)


class Clusters:
    """Online clustering of one call's voices: one unit centroid per speaker, the running mean of its utterances."""

    def __init__(self, threshold: float = JOIN_SIM, max_speakers: int = MAX_SPEAKERS) -> None:
        self.threshold = threshold
        self.max_speakers = max_speakers
        self._centroids: list[np.ndarray] = []
        self._sizes: list[int] = []
        self._last = 1  # an utterance with no voice before any speaker is still "Speaker 1", never 0

    @property
    def count(self) -> int:
        return len(self._centroids)

    def assign(self, emb: np.ndarray | None) -> tuple[int, float | None]:
        """The speaker number (from 1) and the similarity to the chosen centroid, None when nothing was compared."""
        if emb is None:
            return self._last, None
        emb = np.asarray(emb, dtype=np.float32)
        if not self._centroids:
            self._open(emb)
            return self._remember(1, None)
        sims = np.stack(self._centroids) @ emb
        k = int(np.argmax(sims))
        sim = float(sims[k])
        if sim >= self.threshold:
            self._sizes[k] += 1
            moved = self._centroids[k] * (self._sizes[k] - 1) + emb
            self._centroids[k] = (moved / np.linalg.norm(moved)).astype(np.float32)
            return self._remember(k + 1, sim)
        if self.count < self.max_speakers:
            self._open(emb)
            return self._remember(self.count, sim)
        return self._remember(k + 1, sim)  # full: the closest voice takes it, unmoved, so noise cannot drag it away

    def _open(self, emb: np.ndarray) -> None:
        self._centroids.append(emb.copy())
        self._sizes.append(1)

    def _remember(self, n: int, sim: float | None) -> tuple[int, float | None]:
        self._last = n
        return n, sim


class Embeds(Protocol):
    """What VoiceSplit runs on its thread: the Embedder, or a fake in the tests."""

    def embed(self, audio: np.ndarray) -> np.ndarray | None: ...


class VoiceSplit:
    """One call's speaker labels: the embedding runs on its own thread, the clusters move only on the caller's."""

    def __init__(self, embedder: Embeds, clusters: Clusters | None = None, wait_s: float = EMBED_WAIT_S) -> None:
        self.embedder = embedder
        self.clusters = clusters if clusters is not None else Clusters()
        self.wait_s = wait_s
        # the voice thread and its queue of (future, audio), None the sentinel that ends it. A daemon thread, not a
        # ThreadPoolExecutor: the executor's threads are joined at interpreter exit, so a hung ONNX run would keep a
        # stopped pythonw service alive and holding service.lock. Started at the first start()
        self._jobs: queue.Queue[tuple[Future, np.ndarray] | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()  # start() and close(): nothing is queued after the sentinel
        self._closed = False
        # an embedding that outlived wait_s and still holds the only worker: until it ends, lines skip the wait
        self._stuck: Future | None = None
        self._skipped = 0  # lines that went without a voice while it held the worker

    @classmethod
    def load(cls, model_path: Path = VOICE_MODEL) -> VoiceSplit | None:
        """A split over the ONNX model, None when the file is missing or no session opens on it (the captions then
        run with every client line as "Speaker 1")."""
        if not model_path.is_file():
            log.warning("voices off: model missing")
            return None
        try:
            return cls(Embedder(model_path))
        except Exception as exc:  # its text names the path
            log.warning("voices off: model load failed %s", type(exc).__name__)
            return None

    @property
    def speakers(self) -> int:
        return self.clusters.count

    def start(self, audio: np.ndarray) -> Future | None:
        """The utterance's embedding, started on the voice thread. None while a late embedding still holds that
        thread (the line would only queue behind it) and after close."""
        if self._worker_stuck():
            return None
        with self._lock:
            if self._closed:  # the service's stop path: no work after the sentinel, nothing thrown at the caller
                return None
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, name="voice", daemon=True)
                self._thread.start()
            pending: Future = Future()
            self._jobs.put((pending, audio))
            return pending

    def _work(self) -> None:
        """The voice thread: one embedding at a time, until the sentinel. A future cancelled while queued is skipped."""
        while True:
            job = self._jobs.get()
            if job is None:
                return
            pending, audio = job
            if not pending.set_running_or_notify_cancel():
                continue
            try:
                pending.set_result(self.embedder.embed(audio))
            except BaseException as exc:  # handed to the line that waits for it, which logs the type only
                pending.set_exception(exc)

    def label(self, pending: Future | None, use: bool) -> tuple[str, int, float | None]:
        """("Speaker n", n, similarity) for a line. No embedding, a line not used (use=False), an embedding that
        failed, one later than wait_s, or any line while a late one still holds the worker counts as no voice: the
        previous speaker, the clusters untouched. Only an embedding that can still arrive is waited for."""
        emb = None
        if pending is not None and (not use or self._worker_stuck()):
            pending.cancel()  # still queued: skip the work, running: it ends unread
        elif pending is not None:
            try:
                emb = pending.result(timeout=self.wait_s)
            except Exception as exc:  # the type only: the text may name a path
                if pending.done():
                    log.warning("voice embedding skipped: %s", type(exc).__name__)
                else:  # late, and it still holds the only worker
                    self._stuck = pending
                    log.warning("voice embedding stuck: %s after %.1f s, lines go without a voice until it ends",
                                type(exc).__name__, self.wait_s)
        if use and self._stuck is not None:
            self._skipped += 1
        n, sim = self.clusters.assign(emb)
        return f"Speaker {n}", n, sim

    def _worker_stuck(self) -> bool:
        """True while a late embedding still holds the worker. Logs once when it lets go."""
        if self._stuck is None:
            return False
        if not self._stuck.done():
            return True
        log.info("voice embedding free again: %d lines went without a voice", self._skipped)
        self._stuck, self._skipped = None, 0
        return False

    def close(self) -> None:
        """Returns at once: the queued embeddings are cancelled and the thread ends after the one it is on."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            while True:
                try:
                    job = self._jobs.get_nowait()
                except queue.Empty:
                    break
                if job is not None:
                    job[0].cancel()
            self._jobs.put(None)
