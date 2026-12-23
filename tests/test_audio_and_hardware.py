import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from cellmate.audio import AudioIO, Endpointer, HighPass, Player, _resample, dial_tone, ringback_tone, rms_db
from cellmate.config import Config
from cellmate.hardware import Event, SerialInputs, parse_line
from cellmate.timing import TurnTimer

SR = 16000
FRAME = SR * 30 // 1000


def tone(seconds, amp=0.3):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * 32767 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)


def noise(seconds, amp=0.002):
    rng = np.random.default_rng(0)
    return (amp * 32767 * rng.standard_normal(int(seconds * SR))).astype(np.int16)


def feed(ep, audio):
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        if ep.push(audio[i:i + FRAME]):
            return i
    return None


def test_rms_db_sane():
    assert -14 < rms_db(tone(0.1, 0.3)) < -13  # 0.3 * 1/sqrt(2) = -13.5 dBFS
    assert rms_db(np.zeros(480, np.int16)) < -150


def test_endpointer_captures_utterance_and_stops_after_silence():
    ep = Endpointer(threshold_db=-42, silence_to_end_s=0.6)
    audio = np.concatenate([noise(1.0), tone(1.5), noise(2.0)])
    end = feed(ep, audio)
    assert ep.started and end is not None
    dur = len(ep.audio()) / SR
    assert 2.3 < dur < 3.3  # 1.5 s speech + up to 1.0 s preroll + 0.6 s trailing silence


def test_endpointer_ignores_short_click():
    ep = Endpointer(threshold_db=-42, silence_to_end_s=0.6)
    feed(ep, np.concatenate([noise(0.5), tone(0.06), noise(1.0)]))
    assert not ep.started


def test_dial_tone_shape():
    x = dial_tone(0.5)
    assert x.dtype == np.float32 and len(x) == 8000 and np.abs(x).max() <= 0.37


def test_ringback_has_two_bursts_separated_by_silence():
    x = ringback_tone()
    assert x.dtype == np.float32 and len(x) == 23200
    assert 0.3 < np.abs(x[:8800]).max() <= 0.36
    assert not np.any(x[8800:14400])
    np.testing.assert_array_equal(x[:8800], x[14400:])


def test_parse_line():
    assert parse_line(" hook off\r\n") == "HOOK OFF"
    assert parse_line("garbage") is None


def test_wipe_requires_hold():
    s = SerialInputs("/dev/null", 115200, wipe_hold_s=0.2)
    s.handle("WIPE DOWN")
    time.sleep(0.05)
    s.handle("WIPE UP")  # released early
    time.sleep(0.3)
    assert s.events.empty()
    s.handle("WIPE DOWN")
    time.sleep(0.35)
    assert s.events.get_nowait() is Event.WIPE


def test_hook_events():
    s = SerialInputs("/dev/null", 115200, 5)
    s.handle("HOOK OFF")
    s.handle("HOOK ON")
    assert [s.events.get_nowait(), s.events.get_nowait()] == [Event.HOOK_OFF, Event.HOOK_ON]


def test_hook_controller_disconnect_hangs_up_and_cancels_wipe(monkeypatch):
    import serial

    port = MagicMock()
    connection = port.return_value.__enter__.return_value
    connection.readline.side_effect = [b"HOOK OFF\n", b"WIPE DOWN\n", serial.SerialException]
    monkeypatch.setattr(serial, "Serial", port)

    def stop_before_retry(_):
        raise StopIteration

    monkeypatch.setattr("cellmate.hardware.time.sleep", stop_before_retry)
    inputs = SerialInputs("/dev/ttyACM0", 115200, 30)
    with pytest.raises(StopIteration):
        inputs._run()

    connection.write.assert_called_once_with(b"STATE?\n")
    assert inputs.events.get_nowait() is Event.HOOK_OFF
    assert inputs.events.get_nowait() is Event.HOOK_ON
    assert inputs.wipe._timer is None


# ---- persistent output stream ---------------------------------------------


class FakeStream:
    """Calls the callback like a sound card would, one block per pull()."""

    def __init__(self, cb, block=4):
        self.cb, self.block, self.out, self.starts = cb, block, [], 0

    def start(self):
        self.starts += 1

    def stop(self):
        pass

    def close(self):
        pass

    def pull(self, n=1):
        for _ in range(n):
            buf = np.full((self.block, 1), 9.0, np.float32)
            self.cb(buf, self.block, None, None)
            self.out.extend(buf[:, 0].tolist())


def _player(block=4):
    holder = {}
    p = Player(lambda cb: holder.setdefault("s", FakeStream(cb, block)), 16000)
    return p, holder["s"]


def test_player_plays_queued_audio_then_silence():
    p, s = _player()
    p.enqueue(np.array([1, 2, 3], np.float32))
    p.enqueue(np.array([4, 5], np.float32))
    s.pull(2)
    assert s.out == [1, 2, 3, 4, 5, 0, 0, 0]
    assert p.pending() == 0 and s.starts == 1


def test_player_clear_silences_immediately():
    p, s = _player()
    p.enqueue(np.arange(1, 11, dtype=np.float32))
    s.pull(1)
    p.clear()
    s.pull(1)
    assert s.out == [1, 2, 3, 4, 0, 0, 0, 0] and p.pending() == 0


def test_player_reports_when_card_starts_taking_samples():
    p, s = _player()
    p.enqueue(np.ones(3, np.float32))
    assert not p.wait_started(0)
    s.pull(1)
    assert p.wait_started(0)


def test_audioio_play_blocks_until_handed_off_and_marks_audio_start():
    a = AudioIO(Config())
    p, s = _player(block=160)
    a._player = p
    stop = threading.Event()

    def card():
        while not stop.is_set():
            s.pull(1)
            time.sleep(0.001)

    t = threading.Thread(target=card, daemon=True)
    t.start()
    timer = TurnTimer()
    a.play(np.ones(1600, np.float32), 16000, timer)
    stop.set()
    t.join(1)
    assert p.pending() == 0 and "audio_start" in timer.marks
    assert sum(1 for v in s.out if v == 1.0) == 1600


def test_audioio_abort_drops_queued_audio():
    a = AudioIO(Config())
    p, _ = _player()
    a._player = p
    p.enqueue(np.ones(100, np.float32))
    a.abort()
    assert p.pending() == 0


def test_resample_changes_length_only_when_rates_differ():
    x = np.ones(16000, np.float32)
    assert _resample(x, 16000, 16000) is x
    assert len(_resample(x, 16000, 22050)) == 22050


def test_faster_whisper_skips_its_own_vad_and_timestamps(monkeypatch):
    import sys
    import types

    seen = {}

    class FakeModel:
        def __init__(self, *a, **k):
            pass

        def transcribe(self, x, **kw):
            seen.update(kw)
            return iter([types.SimpleNamespace(text=" hello there ")]), None

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    from cellmate.stt import FasterWhisperSTT

    out = FasterWhisperSTT("small.en").transcribe(np.ones(1600, np.int16), 16000)
    assert out == "hello there"
    assert seen["vad_filter"] is False and seen["without_timestamps"] is True


# ---- endpointing on a real handset: low-frequency rumble ------------------
def rumble(seconds, amp_db=-38.0, hz=8.0):
    """Handling rumble / drift well below the voice band, loud enough to cross -42 dBFS unfiltered."""
    t = np.arange(int(seconds * SR)) / SR
    amp = 10 ** (amp_db / 20) * np.sqrt(2) * 32767
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.int16)


def test_highpass_removes_rumble_and_keeps_voice_band():
    hp = HighPass(100, SR)
    low = np.concatenate([hp(f) for f in np.array_split(rumble(1.0), SR // FRAME)])
    hp = HighPass(100, SR)
    voice = np.concatenate([hp(f) for f in np.array_split(tone(1.0), SR // FRAME)])
    assert rms_db(low[SR // 2:]) < rms_db(rumble(1.0)) - 20
    assert abs(rms_db(voice[SR // 2:]) - rms_db(tone(1.0))) < 1.0  # 220 Hz test tone passes


def test_highpass_state_carries_across_frames():
    x = tone(0.12)
    whole = HighPass(100, SR)(x)
    hp = HighPass(100, SR)
    parts = np.concatenate([hp(f) for f in np.split(x, 4)])
    assert np.allclose(whole, parts, atol=1e-6)


def test_turn_ends_despite_handset_rumble():
    audio = np.concatenate([tone(1.5) + rumble(1.5), rumble(3.0)])
    assert feed(Endpointer(threshold_db=-42, silence_to_end_s=1.1), audio) is not None
    assert feed(Endpointer(threshold_db=-42, silence_to_end_s=1.1, highpass_hz=0), audio) is None  # the old bug


def test_soft_start_is_kept_by_preroll():
    # 0.5 s of choppy, quiet-ish speech before it becomes continuous: those words must be kept
    choppy = np.concatenate([tone(0.12), np.zeros(int(0.06 * SR), np.int16)] * 3)
    audio = np.concatenate([np.zeros(SR // 2, np.int16), choppy, tone(1.0), np.zeros(2 * SR, np.int16)])
    ep = Endpointer(threshold_db=-42, silence_to_end_s=1.0)
    feed(ep, audio)
    kept = ep.audio()
    assert len(kept) / SR >= len(choppy) / SR + 1.0 + 0.9  # choppy part + speech + trailing silence


def test_shipped_config_ends_a_turn_after_0_7_s_of_silence():
    from pathlib import Path

    from cellmate.config import load_config

    cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "cellmate.toml")
    assert cfg.audio.silence_to_end_s == 0.7
    ep = Endpointer(cfg.audio.vad_threshold_db, cfg.audio.silence_to_end_s)
    speech = tone(1.0)
    end = feed(ep, np.concatenate([speech, np.zeros(2 * SR, np.int16)]))
    waited = (end + FRAME - len(speech)) / SR
    assert 0.68 <= waited <= 0.75


def _stt_returning(monkeypatch, segments):
    import sys
    import types

    seen = {}

    class FakeModel:
        def __init__(self, *a, **k):
            pass

        def transcribe(self, x, **kw):
            seen.update(kw)
            return iter([types.SimpleNamespace(text=t) for t in segments]), None

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    from cellmate.stt import FasterWhisperSTT

    return FasterWhisperSTT("x"), seen


@pytest.mark.parametrize("segments,reason", [
    ([], "Whisper judged it not speech"),
    ([" you"], "only a stock phrase Whisper invents on noise"),
    (["  "], "empty transcript"),
])
def test_stt_says_why_a_transcript_is_empty(monkeypatch, segments, reason):
    stt, seen = _stt_returning(monkeypatch, segments)
    assert stt.transcribe(np.ones(1600, np.int16), 16000) == ""
    assert stt.last_drop.startswith(reason)  # stock phrases also say which score failed
    assert seen["no_speech_threshold"] == 0.6  # keep Whisper's own check (no temperature-fallback inventions)


def test_stt_clears_drop_reason_on_real_text(monkeypatch):
    stt, _ = _stt_returning(monkeypatch, [" hello there"])
    stt.last_drop = "stale"
    assert stt.transcribe(np.ones(1600, np.int16), 16000) == "hello there"
    assert stt.last_drop is None


# ---- mic hold-off after playback ------------------------------------------
def test_holdoff_ignores_earpiece_tail_at_start_of_listening():
    tail = tone(0.3)  # bleed from the last word still sounding when the mic opens
    audio = np.concatenate([tail, np.zeros(2 * SR, np.int16)])
    assert feed(Endpointer(threshold_db=-42, silence_to_end_s=0.7, min_speech_s=0.25), audio) is not None
    held = Endpointer(threshold_db=-42, silence_to_end_s=0.7, min_speech_s=0.25, holdoff_s=0.15)
    assert feed(held, audio) is None and not held.started  # 0.15 s left of the tail: too short to count


def test_holdoff_frames_are_not_kept_as_preroll():
    ep = Endpointer(threshold_db=-42, silence_to_end_s=0.6, holdoff_s=0.15)
    feed(ep, np.concatenate([np.full(int(0.15 * SR), 20000, np.int16), np.zeros(SR // 2, np.int16),
                             tone(1.0), np.zeros(SR, np.int16)]))
    assert ep.started and not np.any(ep.audio() == 20000)


def test_speech_after_holdoff_still_starts_a_turn():
    ep = Endpointer(threshold_db=-42, silence_to_end_s=0.6, holdoff_s=0.15)
    assert feed(ep, np.concatenate([np.zeros(SR // 5, np.int16), tone(1.0), np.zeros(SR, np.int16)])) is not None


def test_listen_applies_configured_holdoff_plus_output_latency(monkeypatch, fake_sd):
    # Nothing has been played yet (no drain time): hold off from the moment the mic opens, as before.
    import types

    import cellmate.audio as audio_mod

    made = {}

    class FakeEndpointer(Endpointer):
        def __init__(self, *a, **k):
            made.update(k)
            super().__init__(*a, **k)

    monkeypatch.setattr(audio_mod, "Endpointer", FakeEndpointer)
    fake_sd.input_script = [(0.0, np.zeros(480, np.int16))] * 40
    cfg = Config()
    cfg.audio.input_device = "default"
    cfg.audio.no_speech_timeout_s = 0.5
    a = AudioIO(cfg)
    a._player = types.SimpleNamespace(stream=types.SimpleNamespace(latency=0.02))
    assert a.listen().size == 0  # no speech -> empty
    assert abs(made["holdoff_s"] - (cfg.audio.mic_holdoff_s + 0.02)) < 1e-9


def test_shipped_config_holds_off_150_ms():
    from pathlib import Path

    from cellmate.config import load_config

    assert load_config(Path(__file__).resolve().parent.parent / "config" / "cellmate.toml").audio.mic_holdoff_s == 0.15
