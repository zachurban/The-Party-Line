"""A stand-in for the ``sounddevice`` module: devices, format checks and streams, no real audio."""

import types

import numpy as np
import pytest

NUC_DEVICES = [
    {"name": "HDA Intel PCH: ALC233 Analog (hw:0,0)", "hostapi": 0, "max_input_channels": 2,
     "max_output_channels": 2, "default_samplerate": 44100.0},
    {"name": "HDA Intel PCH: HDMI 0 (hw:0,3)", "hostapi": 0, "max_input_channels": 0,
     "max_output_channels": 8, "default_samplerate": 48000.0},
    {"name": "sysdefault", "hostapi": 0, "max_input_channels": 128, "max_output_channels": 128,
     "default_samplerate": 48000.0},
    {"name": "default", "hostapi": 0, "max_input_channels": 32, "max_output_channels": 32,
     "default_samplerate": 44100.0},
]

POP_PHONE = {"name": "Native Union POP Phone: USB Audio (hw:1,0)", "hostapi": 0, "max_input_channels": 1,
             "max_output_channels": 2, "default_samplerate": 48000.0}


class FakeClock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeOutputStream:
    def __init__(self, sd, kw):
        self.sd, self.kw, self.cb = sd, kw, kw["callback"]
        self.latency = sd.output_latency
        self.started = self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        pass

    def close(self):
        self.closed = True

    def pull(self, frames=160):
        buf = np.full((frames, self.kw["channels"]), 9.0, np.float32)
        self.cb(buf, frames, None, None)
        return buf


class FakeInputStream:
    """Delivers ``sd.input_script`` — a list of (clock time, int16 frame) — when entered."""

    def __init__(self, sd, kw):
        self.sd, self.kw, self.cb = sd, kw, kw["callback"]
        self.latency = 0.0

    def __enter__(self):
        self.sd.input_streams.append(self.kw)
        for t, frame in self.sd.input_script:
            if self.sd.clock is not None:
                self.sd.clock.t = t
            self.cb(np.asarray(frame, np.int16)[:, None], len(frame), None, None)
        return self

    def __exit__(self, *a):
        return False


class FakeSD:
    def __init__(self, devices=None, default=(3, 3)):
        self.devices = list(NUC_DEVICES if devices is None else devices)
        self.default = types.SimpleNamespace(device=list(default))
        self.output_latency = 0.02
        self.rejected_output = set()  # (samplerate, channels) the output device refuses
        self.input_ok = True
        self.output_streams: list[FakeOutputStream] = []
        self.input_streams: list[dict] = []
        self.input_script: list = []
        self.clock: FakeClock | None = None

    def query_hostapis(self):
        return ({"name": "ALSA"},)

    def query_devices(self):
        return [dict(d, index=i) for i, d in enumerate(self.devices)]

    def check_output_settings(self, device=None, channels=None, dtype=None, samplerate=None):
        if (samplerate, channels) in self.rejected_output:
            raise ValueError("Invalid sample rate")

    def check_input_settings(self, device=None, channels=None, dtype=None, samplerate=None):
        if not self.input_ok:
            raise ValueError("Invalid sample rate")

    def OutputStream(self, **kw):  # mirrors sounddevice
        s = FakeOutputStream(self, kw)
        self.output_streams.append(s)
        return s

    def InputStream(self, **kw):
        return FakeInputStream(self, kw)


@pytest.fixture
def fake_sd(monkeypatch):
    import cellmate.audio as audio_mod

    sd = FakeSD()
    monkeypatch.setattr(audio_mod, "_sd", lambda: sd)
    return sd
