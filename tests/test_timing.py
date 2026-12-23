import logging
import time
import types

import numpy as np

from cellmate.app import Speaker
from cellmate.audio import Endpointer
from cellmate.config import Config
from cellmate.conversation import Conversation
from cellmate.llm import EchoLLM
from cellmate.memory import Memory
from cellmate.timing import TurnTimer


def test_stages_are_consecutive_and_add_up():
    t = TurnTimer()
    for i, m in enumerate(["speech_end", "endpoint", "stt_done", "first_token", "first_chunk", "tts_done",
                           "audio_start"]):
        t.mark(m, 10.0 + i * 0.1)
    ms = t.stages_ms()
    assert list(ms) == ["eos_wait", "stt", "ttft", "first_sentence", "first_tts", "audio_start", "total"]
    assert all(ms[k] == 100 for k in list(ms)[:-1])
    assert ms["total"] == 600


def test_mark_keeps_first_occurrence():
    t = TurnTimer()
    t.mark("first_token", 1.0)
    t.mark("first_token", 2.0)
    assert t.marks["first_token"] == 1.0


def test_partial_turn_reports_only_known_stages():
    t = TurnTimer()
    t.mark("stt_done", 1.0)
    t.mark("first_token", 1.25)
    assert t.stages_ms() == {"ttft": 250}


def test_log_line_has_numbers_only(caplog, tmp_path):
    cfg = Config()
    conv = Conversation(cfg, EchoLLM("Secret words, here. And more of them."), Memory(tmp_path, "off"), "sys")
    t = TurnTimer()
    t.mark("stt_done")
    conv.timer = t
    out = list(conv.respond("my private diary"))
    with caplog.at_level(logging.INFO, logger="cellmate.timing"):
        t.log()
    line = caplog.records[-1].getMessage()
    assert line.startswith("turn ms: ")
    for word in ("private", "diary", "Secret", "words"):
        assert word not in line
    assert all(p.split("=")[1].lstrip("-").isdigit() for p in line[len("turn ms: "):].split())
    assert out and "first_token" in t.marks and "first_chunk" in t.marks


def test_speaker_marks_tts_and_audio_start():
    class TTS:
        sample_rate = 16000

        def synthesize(self, text):
            return np.zeros(160, np.float32)

    class Audio:
        aborted = False

        def enqueue(self, audio, sr):
            now = time.monotonic()
            return types.SimpleNamespace(started_at=now, dac_at=now + 0.015)

        def drain(self):
            pass

    t = TurnTimer()
    t.mark("speech_end")
    Speaker(TTS(), Audio()).say(["First sentence.", "Two."], t)
    assert t.marks["tts_done"] <= t.marks["audio_start"]
    assert t.extra == {"first_chunk_words": 2, "first_chunk_chars": 15}
    ms = t.stages_ms()
    assert abs(ms["total_to_dac"] - ms["total"] - 15) <= 1


def test_incomplete_turn_has_no_first_audio_total():
    timer = TurnTimer()
    timer.mark("speech_end", 1.0)
    timer.mark("endpoint", 1.7)
    timer.mark("stt_done", 2.0)
    assert timer.stages_ms() == {"eos_wait": 700, "stt": 300}


def test_endpoint_timing_separates_detection_from_capture_shutdown():
    timer = TurnTimer()
    timer.mark("speech_end", 1.0)
    timer.mark("endpoint_decided", 1.72)
    timer.mark("endpoint", 2.0)
    assert timer.stages_ms() == {"eos_wait": 1000, "endpoint_detect": 720, "capture_close": 280}


def test_reply_playback_counts_separately_from_first_audio():
    timer = TurnTimer()
    timer.mark("speech_end", 1.0)
    timer.mark("audio_start", 5.0)
    timer.mark("output_drained", 11.5)
    assert timer.stages_ms() == {"total": 4000, "reply_playback": 6500}


def test_endpointer_exposes_loudness():
    ep = Endpointer(threshold_db=-40, min_speech_s=0.03, frame_s=0.03)
    ep.push(np.zeros(480, np.int16))
    assert ep.loud is False
    ep.push((np.ones(480) * 8000).astype(np.int16))
    assert ep.loud is True


def _fake_sys(tmp_path, temp_milli=None, throttles=(0, 0)):
    from pathlib import Path

    root = Path(tmp_path) / "sys"
    z = root / "class" / "thermal" / "thermal_zone0"
    z.mkdir(parents=True)
    (z / "type").write_text("acpitz\n")
    (z / "temp").write_text("27800\n")
    if temp_milli is not None:
        z3 = root / "class" / "thermal" / "thermal_zone3"
        z3.mkdir(parents=True)
        (z3 / "type").write_text("x86_pkg_temp\n")
        (z3 / "temp").write_text(f"{temp_milli}\n")
    for cpu, n in enumerate(throttles):
        d = root / "devices" / "system" / "cpu" / f"cpu{cpu}" / "thermal_throttle"
        d.mkdir(parents=True)
        (d / "core_throttle_count").write_text(f"{n}\n")
        (d / "package_throttle_count").write_text("0\n")
    return root


def test_thermal_adds_package_temp_and_new_throttle_events(tmp_path):
    from cellmate.timing import Thermal

    root = _fake_sys(tmp_path, temp_milli=95000, throttles=(10, 5))
    th = Thermal(root)
    (root / "devices/system/cpu/cpu0/thermal_throttle/core_throttle_count").write_text("17\n")
    t = TurnTimer()
    t.mark("stt_done", 1.0)
    t.mark("first_token", 1.5)
    th.note(t)
    assert t.extra == {"temp_c": 95, "throttled": 7}
    assert t.summary().endswith("temp_c=95 throttled=7")


def test_thermal_is_silent_without_sensors(tmp_path):
    from cellmate.timing import Thermal

    t = TurnTimer()
    Thermal(_fake_sys(tmp_path, temp_milli=None, throttles=())).note(t)
    assert t.extra == {}


def test_phone_turn_line_includes_temperature(tmp_path, caplog, monkeypatch):
    import cellmate.app as app_mod

    monkeypatch.setattr(app_mod, "Thermal", lambda: type("T", (), {"note": lambda self, t: t.note(temp_c=88)})())
    import time as _t

    from test_phone import FakeAudio, FakeSTT, RecordingTTS

    from cellmate.hardware import Inputs

    cfg = Config()
    cfg.base_dir = __import__("pathlib").Path(__file__).resolve().parent.parent
    phone = app_mod.Phone(cfg, Inputs(), FakeAudio([np.ones(16000, np.int16)]), FakeSTT(["hello there"]),
                          EchoLLM("Okay. Tell me more."), RecordingTTS(), Memory(tmp_path / "var"))
    with caplog.at_level(logging.INFO, logger="cellmate.timing"):
        phone.pick_up()
        for _ in range(100):
            if any("temp_c=88" in r.getMessage() for r in caplog.records):
                break
            _t.sleep(0.02)
        phone.hang_up()
    assert any("temp_c=88" in r.getMessage() for r in caplog.records)
