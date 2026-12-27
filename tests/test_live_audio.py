"""The resampler: device rate and channels to 16 kHz mono, block by block, keeping speech frequencies and length. And
the capture's start on a fake PyAudio: a missing microphone records the other side alone."""
import sys
import types

import numpy as np
import pytest

from live_transcript.audio import SR, Capture, NoAudio, Resampler, pick_input

# WASAPI devices as Windows lists them
ARRAY = {"name": "Microphone Array (Realtek(R) Audio)"}
HEADSET_MIC = {"name": "Headset (Zone Vibe 100)"}
INPUTS = [HEADSET_MIC, ARRAY]


def test_a_headset_output_records_the_headset_mic():
    assert pick_input(INPUTS, ARRAY, {"name": "Headphones (Zone Vibe 100)"}) is HEADSET_MIC


def test_speakers_or_a_monitor_keep_the_default_mic():
    assert pick_input(INPUTS, ARRAY, {"name": "DELL S2725DS (NVIDIA High Definition Audio)"}) is ARRAY
    assert pick_input(INPUTS, ARRAY, {"name": "Speakers (Realtek(R) Audio)"}) is ARRAY


def _blocks(signal: np.ndarray, channels: int, sizes):
    inter = np.repeat(signal[:, None], channels, axis=1).astype(np.float32).reshape(-1)
    i, out = 0, []
    while i < len(inter):
        n = sizes[len(out) % len(sizes)] * channels
        out.append(inter[i:i + n].tobytes())
        i += n
    return out


def _peak_hz(x: np.ndarray) -> float:
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.argmax(spec) * SR / len(x))


def _resample(rate: int, channels: int, freq: float, seconds: float = 2.0, sizes=(4800, 1000, 3333)):
    t = np.arange(int(rate * seconds)) / rate
    r = Resampler(rate, channels)
    return np.concatenate([r(b) for b in _blocks(np.sin(2 * np.pi * freq * t), channels, sizes)])


def test_48k_stereo_keeps_length_and_pitch():
    y = _resample(48000, 2, 1000.0)
    assert abs(len(y) - 2 * SR) <= 2
    assert abs(_peak_hz(y[2000:]) - 1000.0) < 10


def test_48k_removes_what_16k_cannot_hold():
    y = _resample(48000, 1, 11000.0)                 # above the 8 kHz Nyquist of 16 kHz: would alias to 5 kHz
    assert np.sqrt(np.mean(y[2000:] ** 2)) < 0.05    # the sine's RMS is 0.707


def test_44100_uses_interpolation():
    y = _resample(44100, 2, 440.0)
    assert abs(len(y) - 2 * SR) <= 3
    assert abs(_peak_hz(y) - 440.0) < 10


# ---- the start on a fake PyAudio (over RDP before the mic was redirected, WASAPI's
# defaultInputDevice was -1, get_device_info_by_index(-1) raised OSError -9996 and Start captions failed) ----------

SPEAKERS = {"index": 0, "name": "Speakers (Realtek(R) Audio)", "hostApi": 0, "maxInputChannels": 0,
            "maxOutputChannels": 2, "defaultSampleRate": 48000.0, "isLoopbackDevice": False}
LOOPBACK = {"index": 1, "name": "Speakers (Realtek(R) Audio) [Loopback]", "hostApi": 0, "maxInputChannels": 2,
            "maxOutputChannels": 0, "defaultSampleRate": 48000.0, "isLoopbackDevice": True}
MIC = {"index": 2, "name": "Microphone Array (Realtek(R) Audio)", "hostApi": 0, "maxInputChannels": 2,
       "maxOutputChannels": 0, "defaultSampleRate": 48000.0, "isLoopbackDevice": False}


class FakeStream:
    def __init__(self, owner, kw):
        self.owner, self.kw, self.closed = owner, kw, False

    def start_stream(self):
        pass

    def stop_stream(self):
        pass

    def close(self):
        self.closed = True


class FakePyAudio:
    """PyAudioWPatch as Capture.start uses it, over a fixed list of devices. `default_in` -1 is a machine with no
    default recording device, `loopback` False one whose default output has no loopback, `refuse` the device indexes
    whose stream does not open."""
    paWASAPI, paFloat32, paContinue = 13, 1, 0
    made: list = []

    def __init__(self, devices, default_in, default_out=0, loopback=True, refuse=()):
        self.devices, self.default_in, self.default_out = devices, default_in, default_out
        self.loopback, self.refuse = loopback, set(refuse)
        self.streams, self.terminated = [], False
        FakePyAudio.made.append(self)

    def get_host_api_info_by_type(self, kind):
        return {"index": 0, "defaultInputDevice": self.default_in, "defaultOutputDevice": self.default_out}

    def get_device_info_by_index(self, i):
        if not 0 <= i < len(self.devices):
            raise OSError(-9996, "Invalid device info")
        return self.devices[i]

    def get_device_count(self):
        return len(self.devices)

    def get_default_wasapi_loopback(self):
        out = self.get_device_info_by_index(self.default_out)
        found = [d for d in self.devices if d["isLoopbackDevice"] and out["name"] in d["name"]]
        if not self.loopback or not found:
            raise LookupError("No analogue is found for passed device")
        return found[0]

    def open(self, **kw):
        if kw["input_device_index"] in self.refuse:
            raise OSError(-9999, "Unanticipated host error")
        self.streams.append(FakeStream(self, kw))
        return self.streams[-1]

    def terminate(self):
        self.terminated = True


@pytest.fixture
def fake_pa(monkeypatch):
    """Installs a fake pyaudiowpatch whose PyAudio() is made by `make`, set by the test."""
    holder = {}
    FakePyAudio.made = []
    module = types.SimpleNamespace(paWASAPI=13, paFloat32=1, paContinue=0, PyAudio=lambda: holder["make"]())
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", module)
    return holder


def test_no_default_microphone_records_the_other_side_alone(fake_pa):
    fake_pa["make"] = lambda: FakePyAudio([SPEAKERS, LOOPBACK], default_in=-1)
    cap = Capture()
    cap.start()
    [pa] = FakePyAudio.made
    assert [s.kw["input_device_index"] for s in pa.streams] == [LOOPBACK["index"]]
    assert set(cap.devices) == {"client"} and set(cap.resamplers) == {"client"}
    assert cap.has_mic is False and cap.mic_missing == "no input device"
    cap.stop()
    assert pa.terminated and all(s.closed for s in pa.streams)


def test_a_microphone_whose_stream_does_not_open_leaves_the_other_side_recording(fake_pa):
    fake_pa["make"] = lambda: FakePyAudio([SPEAKERS, LOOPBACK, MIC], default_in=2, refuse={2})
    cap = Capture()
    cap.start()
    [pa] = FakePyAudio.made
    assert [s.kw["input_device_index"] for s in pa.streams] == [LOOPBACK["index"]]
    assert set(cap.devices) == {"client"} and cap.has_mic is False and cap.mic_missing == "OSError"


def test_a_microphone_and_the_speakers_record_both_sides(fake_pa):
    fake_pa["make"] = lambda: FakePyAudio([SPEAKERS, LOOPBACK, MIC], default_in=2)
    cap = Capture()
    cap.start()
    [pa] = FakePyAudio.made
    assert sorted(s.kw["input_device_index"] for s in pa.streams) == [LOOPBACK["index"], MIC["index"]]
    assert set(cap.devices) == {"me", "client"} and cap.has_mic is True and cap.mic_missing == ""


@pytest.mark.parametrize("devices, default_in, default_out, what", [
    ([SPEAKERS, LOOPBACK], -1, 0, "no microphone and no speakers"),
    ([MIC], 0, -1, "no speakers to record the other side"),
])
def test_no_loopback_fails_the_start_with_a_clear_error_and_leaves_nothing_open(fake_pa, devices, default_in,
                                                                                 default_out, what):
    fake_pa["make"] = lambda: FakePyAudio(devices, default_in=default_in, default_out=default_out, loopback=False)
    cap = Capture()
    with pytest.raises(NoAudio) as err:
        cap.start()
    assert what in str(err.value)
    assert "Realtek" not in str(err.value)  # no device name in the status error
    [pa] = FakePyAudio.made
    assert pa.terminated and all(s.closed for s in pa.streams)
