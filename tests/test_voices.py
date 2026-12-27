"""The voice module: Kaldi filterbank features, the ONNX wespeaker embedding, online clustering and the VoiceSplit glue."""
import logging
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from live_transcript.voices import SR, VOICE_MODEL, Clusters, Embedder, VoiceSplit, fbank


class _Fixed:
    """An embedder whose `embed` returns the next item, raising it when it is an exception."""

    def __init__(self, items):
        self.items = list(items)

    def embed(self, audio):
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class _Slow:
    """An embedder that sleeps, then returns `emb`."""

    def __init__(self, seconds, emb):
        self.seconds, self.emb = seconds, emb

    def embed(self, audio):
        time.sleep(self.seconds)
        return self.emb


class _Gated:
    """An embedder that hangs until `go` is set, then returns `emb`."""

    def __init__(self, emb):
        self.emb, self.go = emb, threading.Event()

    def embed(self, audio):
        self.go.wait(5)
        return self.emb


class _FlatSession:
    """An ONNX session stand-in whose embeddings have no direction: zeros, then NaN."""

    def __init__(self):
        self.outs = [np.zeros((1, 256), np.float32), np.full((1, 256), np.nan, np.float32)]

    def run(self, names, feeds):
        return [self.outs.pop(0)]


REF = np.load(Path(__file__).parent / "fixtures" / "voice_ref.npz")
needs_model = pytest.mark.skipif(not VOICE_MODEL.exists(), reason="the ONNX model is git-ignored")


def unit(*xs):
    v = np.array(xs + (0.0,) * (256 - len(xs)), dtype=np.float32)
    return v / np.linalg.norm(v)


A, B = unit(1.0), unit(0.0, 1.0)

def test_fbank_matches_torchaudio_on_the_reference_signal():
    f = fbank(REF["audio"])
    assert f.shape == REF["fbank"].shape and f.dtype == np.float32
    assert np.abs(f - REF["fbank"]).max() < 1e-3

def test_fbank_refuses_less_than_one_frame():
    with pytest.raises(ValueError): fbank(np.zeros(399, dtype=np.float32))

@needs_model
def test_embed_matches_pytorch_on_the_reference_signal():
    e = Embedder(VOICE_MODEL).embed(REF["audio"])
    assert e.shape == (256,) and abs(np.linalg.norm(e) - 1) < 1e-5
    assert float(e @ (REF["emb"] / np.linalg.norm(REF["emb"]))) >= 0.9999

@needs_model
def test_embed_is_none_under_one_second():
    assert Embedder(VOICE_MODEL).embed(REF["audio"][:15999]) is None

@needs_model
def test_an_embedding_without_a_direction_is_none_and_warns_once(monkeypatch, caplog):
    e = Embedder(VOICE_MODEL)
    monkeypatch.setattr(e, "_session", _FlatSession())
    assert e.embed(REF["audio"]) is None and e.embed(REF["audio"]) is None  # zeros, then NaN
    assert caplog.text.count("without a direction") == 1
    assert str(VOICE_MODEL) not in caplog.text and "nan" not in caplog.text.lower()

def test_a_returning_voice_keeps_its_number():
    c = Clusters()
    assert [c.assign(x)[0] for x in (A, B, unit(1.0, 0.1))] == [1, 2, 1] and c.count == 2

def test_an_utterance_without_a_voice_takes_the_previous_number():
    c = Clusters()
    assert [c.assign(x) for x in (None, A, None, B, None)] == [(1, None), (1, None), (1, None), (2, 0.0), (2, None)]

def test_the_join_rule_is_similarity_at_least_the_threshold():
    v = unit(0.3, 0.9)
    sim = v[0]  # its similarity to A, exact whatever the order of the sum
    c = Clusters(threshold=float(sim)); c.assign(A)
    assert c.assign(v)[0] == 1                                     # exactly at the threshold joins
    c = Clusters(threshold=float(np.nextafter(sim, np.float32(1)))); c.assign(A)
    assert c.assign(v)[0] == 2                                     # just under it opens a speaker

def test_past_eight_speakers_an_utterance_joins_the_closest_and_does_not_move_it():
    c = Clusters(max_speakers=8)
    for i in range(8): c.assign(unit(*([0.0] * i + [1.0])))
    before, sizes = [x.copy() for x in c._centroids], list(c._sizes)
    n, sim = c.assign(unit(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))  # a ninth direction
    assert c.count == 8 and 1 <= n <= 8 and sim == 0.0                    # orthogonal to every voice
    assert all(np.array_equal(a, b) for a, b in zip(before, c._centroids)) and c._sizes == sizes

def test_a_split_labels_speakers_in_order():
    s = VoiceSplit(_Fixed([A, B, A]))
    assert [s.label(s.start(np.zeros(SR)), use=True)[0] for _ in range(3)] == ["Speaker 1", "Speaker 2", "Speaker 1"]

def test_a_failing_embedding_keeps_the_previous_speaker(caplog):
    s = VoiceSplit(_Fixed([A, RuntimeError("secret path C:\\x")]))
    s.label(s.start(np.zeros(SR)), use=True)
    assert s.label(s.start(np.zeros(SR)), use=True)[:2] == ("Speaker 1", 1)
    assert "RuntimeError" in caplog.text and "secret" not in caplog.text

def test_a_slow_embedding_gives_up_after_the_wait():
    s = VoiceSplit(_Slow(0.5, B), wait_s=0.1)
    got = s.label(s.start(np.zeros(SR)), use=True)
    s.close()
    assert got[:2] == ("Speaker 1", 1) and s.speakers == 0

def test_while_a_late_embedding_holds_the_worker_the_next_line_does_not_wait(caplog):
    s = VoiceSplit(_Slow(0.5, B), wait_s=0.1)
    s.label(s.start(np.zeros(SR)), use=True)  # late: the worker still sleeps
    t = time.perf_counter()
    got = s.label(s.start(np.zeros(SR)), use=True)
    took = time.perf_counter() - t
    s.close()
    assert got[:2] == ("Speaker 1", 1) and took < 0.03 and s.speakers == 0
    assert caplog.text.count("stuck") == 1

def test_a_late_embedding_that_ends_frees_the_worker_again(caplog):
    caplog.set_level(logging.INFO, logger="live")
    s = VoiceSplit(_Gated(B), wait_s=0.1)
    s.label(s.start(np.zeros(SR)), use=True)  # hangs past the wait
    assert s.start(np.zeros(SR)) is None       # nothing queues behind it
    s.label(None, use=True)
    s.embedder.go.set()
    s._stuck.result(timeout=2)
    got = s.label(s.start(np.zeros(SR)), use=True)
    s.close()
    assert got[:2] == ("Speaker 1", 1) and s.speakers == 1  # this line's voice was used
    assert caplog.text.count("stuck") == 1 and caplog.text.count("free again: 2 lines") == 1

def test_a_line_not_used_does_not_move_the_clusters():
    s = VoiceSplit(_Fixed([A, B]))
    s.label(s.start(np.zeros(SR)), use=True)
    assert s.label(s.start(np.zeros(SR)), use=False)[:2] == ("Speaker 1", 1) and s.speakers == 1
    s = VoiceSplit(_Slow(0.5, B))  # nor does it wait for its voice
    t = time.perf_counter()
    got = s.label(s.start(np.zeros(SR)), use=False)
    took = time.perf_counter() - t
    s.close()
    assert got[:2] == ("Speaker 1", 1) and took < 0.03 and s.speakers == 0

def test_start_after_close_is_none_and_the_line_keeps_the_previous_speaker():
    s = VoiceSplit(_Fixed([A, B]))
    s.label(s.start(np.zeros(SR)), use=True)
    s.close()
    pending = s.start(np.zeros(SR))
    assert pending is None and s.label(pending, use=True)[:2] == ("Speaker 1", 1)

def test_the_voice_thread_is_a_daemon_and_close_does_not_wait_for_a_running_embedding():
    # a hung ONNX run must never keep a stopped service alive: the thread is a daemon, close() returns at once, the
    # queued work is cancelled and the thread ends after the embedding it is on
    s = VoiceSplit(_Gated(A))
    running = s.start(np.zeros(SR))
    deadline = time.monotonic() + 2
    while not running.running() and time.monotonic() < deadline:
        time.sleep(0.005)
    queued = s.start(np.zeros(SR))
    thread = s._thread
    t = time.perf_counter()
    s.close()
    took = time.perf_counter() - t
    assert running.running() and thread.daemon and thread.name == "voice" and took < 0.05
    assert queued.cancelled() and s.start(np.zeros(SR)) is None
    s.embedder.go.set()
    thread.join(timeout=2)
    assert not thread.is_alive() and running.result(timeout=0) is A


def test_load_without_a_model_is_none(tmp_path, caplog):
    assert VoiceSplit.load(tmp_path / "none.onnx") is None and str(tmp_path) not in caplog.text
    assert "voices off: model missing" in caplog.text

def test_load_of_a_broken_model_is_none(tmp_path, caplog):
    bad = tmp_path / "bad.onnx"; bad.write_bytes(b"not onnx")
    assert VoiceSplit.load(bad) is None and str(tmp_path) not in caplog.text
    assert "voices off: model load failed" in caplog.text
