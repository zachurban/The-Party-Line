"""Handset output: resampling, sentence shaping, back-to-back playback, drain-aware hold-off,
synthesis failures, strict device selection. sounddevice is faked throughout (tests/conftest.py)."""

import logging
import threading
import time

import numpy as np
import pytest
from conftest import POP_PHONE, FakeClock

from cellmate.app import Speaker
from cellmate.audio import (
    AudioDeviceError,
    AudioIO,
    Endpointer,
    Player,
    edge_fade,
    resample,
    resolve_device,
    shape_chunk,
    trim_silence,
)
from cellmate.config import Config, load_config
from cellmate.timing import TurnTimer

# ---- resampler ---------------------------------------------------------------


def sine(f, sr, seconds=1.0, amp=0.5):
    return (amp * np.sin(2 * np.pi * f * np.arange(int(seconds * sr)) / sr)).astype(np.float32)


def peak_hz_and_amp(y, sr):
    w = np.hanning(len(y))
    spec = np.abs(np.fft.rfft(y * w)) * 2 / w.sum()
    k = int(np.argmax(spec))
    return k * sr / len(y), spec[k]


@pytest.mark.parametrize("sr_from", [24000, 22050, 16000])
def test_resampled_sine_keeps_pitch_and_level(sr_from):
    y = resample(sine(1000, sr_from), sr_from, 48000)
    assert len(y) == 48000 and y.dtype == np.float32
    hz, amp = peak_hz_and_amp(y[4800:-4800], 48000)
    assert abs(hz - 1000) < 2 and abs(amp - 0.5) < 0.005
    ideal = 0.5 * np.sin(2 * np.pi * 1000 * np.arange(len(y)) / 48000)
    assert np.max(np.abs(y[2400:-2400] - ideal[2400:-2400])) < 1e-4  # sample-accurate: no delay, no drift
    assert np.max(np.abs(y[2400:-2400])) <= 0.5 * 1.001  # (the test sine itself starts/stops abruptly)


def test_resampler_leaves_no_images():
    # 8 kHz from a 22.05 kHz voice: linear interpolation would leave an image at 14.05 kHz ~20 dB down.
    y = resample(sine(8000, 22050), 22050, 48000)[4800:-4800]
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    freqs = np.fft.rfftfreq(len(y), 1 / 48000)
    image = spec[freqs > 11025].max()
    assert 20 * np.log10(image / spec.max()) < -70
    lin = np.interp(np.linspace(0, 22050, 48000, endpoint=False), np.arange(22050), sine(8000, 22050))[4800:-4800]
    lspec = np.abs(np.fft.rfft(lin * np.hanning(len(lin))))
    assert 20 * np.log10(lspec[freqs > 11025].max() / lspec.max()) > -40  # what we replaced


def test_resample_identity_and_lengths():
    x = np.ones(16000, np.float32)
    assert resample(x, 24000, 24000) is x
    assert len(resample(x, 16000, 22050)) == 22050
    assert len(resample(np.ones(2400, np.float32), 24000, 48000)) == 4800
    assert resample(np.zeros(0, np.float32), 24000, 48000).size == 0


def test_full_scale_audio_is_clipped_not_wrapped(fake_sd):
    a, _, s = _audio_with_player(rate=48000)
    square = np.where(sine(500, 24000, 0.1) >= 0, 1.0, -1.0).astype(np.float32)  # Gibbs overshoot after filtering
    a.enqueue(square, 24000)
    out = np.concatenate([s.pull(480)[:, 0] for _ in range(11)])
    assert np.max(np.abs(out)) <= 1.0 and np.max(np.abs(out)) > 0.99


# ---- trimming, fades, gap ----------------------------------------------------


def test_trim_keeps_speech_and_a_short_natural_margin():
    sr = 24000
    x = np.concatenate([np.zeros(sr // 2), sine(300, sr, 0.2, 0.3), np.zeros(sr // 2)]).astype(np.float32)
    y = trim_silence(x, sr)
    assert 0.2 + 2 * 0.055 <= len(y) / sr <= 0.2 + 2 * 0.065
    assert np.allclose(np.abs(y).max(), 0.3, atol=1e-3)


def test_trim_treats_faint_hiss_as_silence_but_keeps_quiet_speech():
    sr = 24000
    rng = np.random.default_rng(1)
    hiss = (10 ** (-60 / 20) * rng.standard_normal(sr)).astype(np.float32)
    quiet = sine(300, sr, 0.3, 10 ** (-40 / 20) * np.sqrt(2))  # -40 dBFS RMS
    y = trim_silence(np.concatenate([hiss, quiet, hiss]), sr)
    assert 0.3 <= len(y) / sr <= 0.3 + 0.13


def test_all_silent_chunk_is_left_alone():
    x = np.zeros(800, np.float32)
    assert trim_silence(x, 16000) is x


def test_edge_fade_removes_the_step_at_an_abrupt_end():
    x = np.full(2400, 0.5, np.float32)  # a voice that stops dead mid-sample
    y = edge_fade(x, 24000)
    assert abs(y[0]) < 0.001 and abs(y[-1]) < 0.001
    assert np.max(np.abs(np.diff(y))) < 0.02  # no jump bigger than the ramp
    assert np.all(y[72:-72] == 0.5)  # only the 3 ms edges change
    assert np.all(x == 0.5)  # input untouched


def test_shape_chunk_converts_int16():
    y = shape_chunk(np.full(1600, 16384, np.int16), 16000)
    assert y.dtype == np.float32 and abs(y[800] - 0.5) < 1e-6


def test_gap_config_defaults_and_deprecated_alias(tmp_path):
    assert Config().tts.sentence_gap_s == 0.03
    from pathlib import Path

    shipped = load_config(Path(__file__).resolve().parent.parent / "config" / "cellmate.toml")
    assert shipped.tts.sentence_gap_s == 0.03 and shipped.audio.output_sample_rate == 48000
    old = tmp_path / "old.toml"
    old.write_text("[tts]\nsentence_pause_s = 0.02\n")
    assert load_config(old).tts.sentence_gap_s == 0.02
    bad = tmp_path / "bad.toml"
    bad.write_text("[tts]\nsentence_gap_s = -0.1\n")
    with pytest.raises(ValueError, match="sentence_gap_s"):
        load_config(bad)


# ---- player: drain time ------------------------------------------------------


def _player(sr=1000, block=4, clock=None):
    holder = {}

    class S:
        latency = 0.05

        def __init__(self, cb):
            self.cb = cb

        def start(self):
            pass

        def pull(self):
            buf = np.full((block, 1), 9.0, np.float32)
            self.cb(buf, block, None, None)
            return buf[:, 0].tolist()

    p = Player(lambda cb: holder.setdefault("s", S(cb)), sr, clock=clock or FakeClock())
    return p, holder["s"]


def test_player_records_when_the_card_took_the_last_sample():
    clock = FakeClock(10.0)
    p, s = _player(clock=clock)
    p.enqueue(np.ones(6, np.float32))
    s.pull()
    assert p.drained_at is None  # handed off 4 of 6
    clock.t = 10.5
    assert s.pull() == [1, 1, 0, 0]
    assert p.drained_at == pytest.approx(10.5 + 2 / 1000)  # last sample is 2 samples into this buffer
    assert p.latency == 0.05


def test_player_marks_when_each_chunk_starts():
    clock = FakeClock(1.0)
    p, s = _player(clock=clock)
    a, b = p.enqueue(np.ones(4, np.float32)), p.enqueue(np.ones(4, np.float32))
    s.pull()
    clock.t = 2.0
    s.pull()
    assert a.started_at == 1.0 and b.started_at == 2.0


def test_player_clear_counts_as_drain():
    clock = FakeClock(3.0)
    p, s = _player(clock=clock)
    p.enqueue(np.ones(100, np.float32))
    s.pull()
    p.clear()
    assert p.drained_at == 3.0 and p.queued() == 0 and s.pull() == [0, 0, 0, 0]


def test_player_copies_mono_to_every_channel():
    holder = {}

    class S:
        def __init__(self, cb):
            self.cb = cb

        def start(self):
            pass

    p = Player(lambda cb: holder.setdefault("s", S(cb)), 1000, channels=2)
    p.enqueue(np.array([0.1, 0.2], np.float32))
    buf = np.full((3, 2), 9.0, np.float32)
    holder["s"].cb(buf, 3, None, None)
    assert np.allclose(buf, [[0.1, 0.1], [0.2, 0.2], [0, 0]])


# ---- AudioIO + Speaker against a fake card -------------------------------------


def _audio_with_player(rate=16000, clock=None, cfg=None):
    cfg = cfg or Config()
    cfg.audio.input_device = cfg.audio.output_device = "default"
    cfg.audio.output_sample_rate = rate
    a = AudioIO(cfg, clock=clock or time.monotonic)
    a.open_output(16000)
    return a, a._player, a._player.stream


class Card:
    """Pulls blocks from the output stream in the background, like a sound card."""

    def __init__(self, stream, block=160, period_s=0.002):
        self.stream, self.block, self.period, self.out = stream, block, period_s, []
        self._stop = threading.Event()
        self.t = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self._stop.is_set():
            self.out.extend(self.stream.pull(self.block)[:, 0].tolist())
            time.sleep(self.period)

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.t.join(1)


class ToneTTS:
    """Sentence k is a constant level (k+1)/10 for 0.1 s: easy to find in the output."""

    sample_rate = 16000

    def __init__(self, fail_on=None):
        self.fail_on, self.calls = fail_on, 0

    def synthesize(self, text):
        self.calls += 1
        if self.fail_on is not None and self.calls == self.fail_on:
            raise RuntimeError(f"cannot pronounce {text!r}")
        return np.full(1600, float(text), np.float32)


def runs(out):
    """[(value, length)] of consecutive equal samples."""
    out = np.asarray(out)
    edges = np.flatnonzero(np.diff(out)) + 1
    starts = np.concatenate([[0], edges])
    ends = np.concatenate([edges, [len(out)]])
    return [(float(out[s]), int(e - s)) for s, e in zip(starts, ends)]


def test_chunks_are_queued_while_the_previous_one_plays(fake_sd):
    a, p, s = _audio_with_player()
    t = threading.Thread(target=Speaker(ToneTTS(), a, 0.03).say, args=(["0.1", "0.2", "0.3"],), daemon=True)
    t.start()
    for _ in range(200):
        if p.queued() == 2:
            break
        time.sleep(0.005)
    assert p.queued() == 2  # the next sentence is already waiting before the card has taken anything...
    time.sleep(0.05)
    assert p.queued() == 2  # ...but no more than that (bounded look-ahead)
    with Card(s):
        t.join(5)
    assert not t.is_alive()


def test_sentences_play_back_to_back_in_order_with_one_short_gap(fake_sd):
    a, p, s = _audio_with_player()
    timer = TurnTimer()
    with Card(s) as card:
        Speaker(ToneTTS(), a, 0.03).say(["0.1", "0.2", "0.3", "0.4"], timer)
        time.sleep(0.02)
    assert p.pending() == 0
    plateaus = [round(v, 4) for v, n in runs(card.out) if n > 1000 and v != 0]
    assert plateaus == [0.1, 0.2, 0.3, 0.4]  # no reordering, nothing lost
    first = next(i for i, v in enumerate(card.out) if v != 0)
    last = max(i for i, v in enumerate(card.out) if v != 0)
    silences = [n for v, n in runs(card.out[first:last + 1]) if v == 0]
    assert silences == [480, 480, 480]  # exactly the 30 ms gap between sentences, never a starved card
    assert timer.marks["tts_done"] <= timer.marks["audio_start"]


def test_hang_up_clears_queued_audio_at_once(fake_sd):
    a, p, s = _audio_with_player()

    class Slow(ToneTTS):
        def synthesize(self, text):
            return np.full(16000, float(text), np.float32)  # 1 s each

    with Card(s, period_s=0.01):
        t = threading.Thread(target=Speaker(Slow(), a, 0.03).say, args=(["0.1", "0.2", "0.3"],), daemon=True)
        t.start()
        for _ in range(200):
            if p.queued() == 2:
                break
            time.sleep(0.005)
        t0 = time.monotonic()
        a.abort()
        t.join(1)
        assert not t.is_alive() and time.monotonic() - t0 < 0.5
        assert p.pending() == 0 and p.queued() == 0
    assert s.pull(160)[:, 0].tolist() == [0.0] * 160


def test_enqueue_after_abort_plays_nothing(fake_sd):
    a, p, _ = _audio_with_player()
    a.abort()
    assert a.enqueue(np.ones(100, np.float32), 16000) is None
    assert p.pending() == 0


def test_tones_play_through_the_resampler(fake_sd):
    a, _, s = _audio_with_player(rate=48000)
    with Card(s, block=480) as card:
        a.tone("ack")
    out = np.asarray(card.out)
    voiced = out[np.abs(out) > 0.01]
    assert len(voiced) > 0.1 * 48000 and np.abs(out).max() <= 0.26


# ---- hold-off measured from the real end of playback ---------------------------


def _frames(t0, n, loud_until=None, frame_s=0.03):
    """n mic frames, delivered at clock times t0 + (i+1)*frame_s; loud while their start < loud_until."""
    out = []
    for i in range(n):
        start = t0 + i * frame_s
        loud = loud_until is not None and start < loud_until
        f = (np.sin(np.arange(480) / 3) * (9000 if loud else 0)).astype(np.int16)
        out.append((start + frame_s, f))
    return out


def test_holdoff_starts_when_the_last_sample_left_the_card(fake_sd):
    clock = FakeClock(0.0)
    fake_sd.clock = clock
    cfg = Config()
    cfg.audio.no_speech_timeout_s = 1.0
    a, p, s = _audio_with_player(clock=clock, cfg=cfg)
    p.enqueue(np.ones(1600, np.float32))
    clock.t = 5.0  # handed to the card long after it was queued
    for _ in range(10):
        s.pull(160)
    assert p.drained_at == pytest.approx(5.01)  # last sample sat 160 samples into the final buffer
    cutoff = p.drained_at + 0.02 + cfg.audio.mic_holdoff_s  # + output latency + hold-off
    # The mic opens at the drain; loud earpiece bleed captured before the cutoff must be ignored.
    fake_sd.input_script = _frames(5.01, 60, loud_until=cutoff)
    assert a.listen().size == 0
    # The same bleed lasting well past the cutoff is heard: the cutoff is not later than it should be.
    fake_sd.input_script = _frames(5.01, 80, loud_until=cutoff + 0.5)
    assert a.listen().size > 0


def test_no_holdoff_when_playback_ended_long_ago(fake_sd, monkeypatch):
    import cellmate.audio as audio_mod

    made = {}

    class SpyEndpointer(Endpointer):
        def __init__(self, *a, **k):
            made.update(k)
            super().__init__(*a, **k)

    monkeypatch.setattr(audio_mod, "Endpointer", SpyEndpointer)
    clock = FakeClock(0.0)
    fake_sd.clock = clock
    a, p, s = _audio_with_player(clock=clock)
    p.enqueue(np.ones(160, np.float32))
    s.pull(160)
    fake_sd.input_script = _frames(30.0, 80, loud_until=30.6)  # speech right as the mic opens
    assert a.listen().size > 0
    assert made["holdoff_s"] == 0.0


def test_listen_waits_for_queued_audio_to_drain(fake_sd):
    a, p, s = _audio_with_player()
    a.cfg.no_speech_timeout_s = 0.3
    p.enqueue(np.ones(16000, np.float32))
    fake_sd.input_script = _frames(0, 20)
    with Card(s, block=1600, period_s=0.005):
        assert a.listen().size == 0
    assert p.pending() == 0  # never listened while our own voice was still queued


# ---- synthesis failures ---------------------------------------------------------


@pytest.mark.parametrize("fail_on", [1, 2])
def test_synthesis_failure_ends_the_reply_and_the_mic_still_works(fake_sd, caplog, fail_on):
    clock = FakeClock(100.0)
    fake_sd.clock = clock
    a, p, s = _audio_with_player(clock=clock)
    timer = TurnTimer()
    with caplog.at_level(logging.INFO), Card(s) as card:
        Speaker(ToneTTS(fail_on=fail_on), a, 0.03).say(["0.1", "0.2", "0.3"], timer)
        time.sleep(0.02)
    assert [round(v, 4) for v, n in runs(card.out) if n > 1000 and v != 0] == ([] if fail_on == 1 else [0.1])
    assert ("audio_start" in timer.marks) == (fail_on == 2)
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors == ["speech synthesis failed (RuntimeError); ending this reply"]
    assert not any("pronounce" in r.getMessage() or "'0." in r.getMessage() for r in caplog.records)
    assert not a.aborted and p.pending() == 0
    fake_sd.input_script = _frames(101.0, 100, loud_until=102.0)
    assert a.listen().size > 0  # the next turn is heard


# ---- devices -------------------------------------------------------------------


def devs(fake):
    from cellmate.audio import query_devices

    return query_devices()


def test_resolve_by_unique_name_substring(fake_sd):
    fake_sd.devices.append(POP_PHONE)
    d = resolve_device("POP Phone", "output", devs(fake_sd))
    assert d.index == 4 and d.hostapi == "ALSA"
    assert resolve_device("pop phone", "input", devs(fake_sd)).index == 4


def test_resolve_by_alsa_card_id(fake_sd, tmp_path):
    fake_sd.devices.append(POP_PHONE)
    (tmp_path / "card1").mkdir()
    (tmp_path / "Phone").symlink_to("card1")
    (tmp_path / "card0").mkdir()
    (tmp_path / "PCH").symlink_to("card0")
    assert resolve_device("hw:CARD=Phone", "output", devs(fake_sd), proc_asound=tmp_path).index == 4
    assert resolve_device("hw:CARD=PCH,DEV=0", "input", devs(fake_sd), proc_asound=tmp_path).index == 0
    assert resolve_device("CARD=PCH,DEV=3", "output", devs(fake_sd), proc_asound=tmp_path).index == 1
    with pytest.raises(AudioDeviceError, match="no ALSA card with id 'Nope'"):
        resolve_device("hw:CARD=Nope", "output", devs(fake_sd), proc_asound=tmp_path)


def test_default_only_when_asked_for(fake_sd):
    assert resolve_device("default", "output", devs(fake_sd)).name == "default"
    fake_sd.devices = [d for d in fake_sd.devices if d["name"] != "default"]
    fake_sd.default.device = [0, 1]
    assert resolve_device("default", "output", devs(fake_sd)).index == 1  # PortAudio's default output
    with pytest.raises(AudioDeviceError, match="audio.output_device = None: not set"):
        resolve_device(None, "output", devs(fake_sd))


def test_missing_device_is_an_error_naming_the_setting_and_listing_devices(fake_sd):
    with pytest.raises(AudioDeviceError) as e:
        resolve_device("POP Phone", "output", devs(fake_sd))
    msg = str(e.value)
    assert msg.startswith("audio.output_device = 'POP Phone': no output device name contains 'POP Phone'")
    assert "Available output devices:" in msg and "HDMI 0" in msg and "ALC233 Analog" in msg


def test_input_only_match_does_not_satisfy_output(fake_sd):
    fake_sd.devices.append({"name": "USB Mic (hw:2,0)", "hostapi": 0, "max_input_channels": 1,
                            "max_output_channels": 0, "default_samplerate": 48000.0})
    assert resolve_device("USB Mic", "input", devs(fake_sd)).index == 4
    with pytest.raises(AudioDeviceError, match="no output device"):
        resolve_device("USB Mic", "output", devs(fake_sd))


def test_ambiguous_name_is_an_error(fake_sd):
    with pytest.raises(AudioDeviceError, match="matches 2 output devices"):
        resolve_device("HDA Intel PCH", "output", devs(fake_sd))


def test_numeric_index_is_accepted_with_a_warning(fake_sd, caplog):
    with caplog.at_level(logging.WARNING):
        assert resolve_device(0, "output", devs(fake_sd)).index == 0
        assert resolve_device("1", "output", devs(fake_sd)).index == 1
    assert "numeric index" in caplog.text
    with pytest.raises(AudioDeviceError, match="no input device has index 1"):
        resolve_device(1, "input", devs(fake_sd))  # HDMI has no inputs


def test_unavailable_output_never_falls_back_to_speakers(fake_sd):
    cfg = Config()
    cfg.audio.input_device = "default"
    cfg.audio.output_device = "POP Phone"  # not plugged in
    a = AudioIO(cfg)
    with pytest.raises(AudioDeviceError, match="audio.output_device"):
        a.open_output(24000)
    assert fake_sd.output_streams == [] and a._player is None
    with pytest.raises(AudioDeviceError):
        a.play(np.ones(100, np.float32), 24000)  # playing later doesn't quietly pick a device either
    assert fake_sd.output_streams == []


def test_unavailable_input_fails_at_startup(fake_sd):
    cfg = Config()
    cfg.audio.input_device = "POP Phone"
    cfg.audio.output_device = "default"
    with pytest.raises(AudioDeviceError, match="audio.input_device = 'POP Phone'"):
        AudioIO(cfg).open_output(24000)
    assert fake_sd.output_streams == []


def test_input_that_cannot_record_16k_mono_fails_clearly(fake_sd):
    fake_sd.input_ok = False
    cfg = Config()
    cfg.audio.input_device = cfg.audio.output_device = "ALC233"
    with pytest.raises(AudioDeviceError, match="can't record 16000 Hz mono"):
        AudioIO(cfg).open_output(24000)


def test_output_opens_on_the_resolved_device_at_the_configured_rate(fake_sd):
    fake_sd.devices.append(POP_PHONE)
    cfg = Config()
    cfg.audio.input_device = cfg.audio.output_device = "POP Phone"
    a = AudioIO(cfg)
    a.open_output(24000)
    kw = fake_sd.output_streams[0].kw
    assert kw["device"] == 4 and kw["samplerate"] == 48000 and kw["channels"] == 1
    assert a._player.sample_rate == 48000
    a.open_output(24000)
    assert len(fake_sd.output_streams) == 1  # opened once
    fake_sd.input_script = _frames(0, 20)
    a.cfg.no_speech_timeout_s = 0.3
    a.listen()
    assert fake_sd.input_streams[0]["device"] == 4


def test_output_rate_zero_means_the_voices_own_rate(fake_sd):
    cfg = Config()
    cfg.audio.input_device = cfg.audio.output_device = "default"
    cfg.audio.output_sample_rate = 0
    a = AudioIO(cfg)
    a.open_output(24000)  # e.g. Kokoro
    assert fake_sd.output_streams[0].kw["samplerate"] == 24000


def test_stereo_only_device_gets_two_channels(fake_sd):
    fake_sd.rejected_output = {(48000, 1)}
    cfg = Config()
    cfg.audio.input_device = cfg.audio.output_device = "ALC233"
    a = AudioIO(cfg)
    a.open_output(24000)
    kw = fake_sd.output_streams[0].kw
    assert kw["samplerate"] == 48000 and kw["channels"] == 2


def test_device_rate_used_if_configured_rate_refused(fake_sd):
    fake_sd.rejected_output = {(48000, 1), (48000, 2)}
    cfg = Config()
    cfg.audio.input_device = cfg.audio.output_device = "ALC233"
    a = AudioIO(cfg)
    a.open_output(24000)
    assert fake_sd.output_streams[0].kw["samplerate"] == 44100


# ---- doctor ----------------------------------------------------------------------


def test_doctor_lists_inputs_and_outputs_and_resolution(fake_sd, monkeypatch, capsys, tmp_path):
    import types

    import cellmate.__main__ as cli
    from cellmate import netlock

    monkeypatch.setattr(cli, "make_llm", lambda cfg: types.SimpleNamespace(healthy=lambda: True))
    monkeypatch.setattr(netlock, "unit_is_locked", lambda unit: None)
    cfg = Config()
    cfg.base_dir = tmp_path
    cfg.tts.backend = "none"
    cfg.stt.backend = "none"
    cfg.audio.input_device = "default"
    cfg.audio.output_device = "POP Phone"
    cli.cmd_doctor(cfg, types.SimpleNamespace(verbose=False))
    out = capsys.readouterr().out
    inputs = out[out.index("Input devices:"):out.index("Output devices:")]
    outputs = out[out.index("Output devices:"):out.index("[ok] audio.input_device")]
    assert "HDMI" not in inputs and "[1] HDA Intel PCH: HDMI 0 (hw:0,3)  (ALSA, 8 ch, 48000 Hz)" in outputs
    assert "[0] HDA Intel PCH: ALC233 Analog (hw:0,0)  (ALSA, 2 ch, 44100 Hz)" in inputs
    assert "[ok] audio.input_device = 'default' -> [3] default (ALSA)" in out
    assert "[!!] audio.output_device = 'POP Phone' does not resolve" in out
    assert "no output device name contains 'POP Phone'" in out
