"""Dropped turns are decided by Whisper's scores and loudness, not by words alone."""

import logging
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from cellmate.audio import rms_db

SR = 16000
ROOT = Path(__file__).resolve().parent.parent


def voice(db: float, seconds: float = 0.8, hz: float = 300.0) -> np.ndarray:
    """A voice-band tone at a given dBFS RMS."""
    t = np.arange(int(seconds * SR)) / SR
    amp = 10 ** (db / 20) * np.sqrt(2) * 32767
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.int16)


def seg(text, no_speech_prob=0.05, avg_logprob=-0.3, compression_ratio=0.9, tokens=(1, 2, 3)):
    return types.SimpleNamespace(text=text, no_speech_prob=no_speech_prob, avg_logprob=avg_logprob,
                                 compression_ratio=compression_ratio, tokens=list(tokens))


def make_stt(monkeypatch, segments, **kw):
    seen = {}

    class FakeModel:
        def __init__(self, *a, **k):
            pass

        def transcribe(self, x, **k):
            seen.update(k)
            return iter(list(segments)), None

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    from cellmate.stt import FasterWhisperSTT

    return FasterWhisperSTT("x", **kw), seen


LOUD, QUIET = voice(-20.0), voice(-45.0)


def test_test_audio_is_at_the_intended_level():
    assert abs(rms_db(LOUD) + 20) < 0.2 and abs(rms_db(QUIET) + 45) < 0.2


def test_peak_loudness_finds_the_loudest_300_ms_and_ignores_rumble():
    from cellmate.stt import peak_loudness_db

    x = np.concatenate([voice(-50, 1.0), voice(-22, 0.4), voice(-50, 1.0)])
    assert abs(peak_loudness_db(x, SR) + 22) < 1.0
    t = np.arange(SR) / SR
    rumble = (10 ** (-30 / 20) * np.sqrt(2) * 32767 * np.sin(2 * np.pi * 8 * t)).astype(np.int16)
    assert peak_loudness_db(rumble, SR) < -50  # the endpointer's high-pass removes it
    assert peak_loudness_db(voice(-20, 0.1), SR) > -21.5  # shorter than the window: whole clip


@pytest.mark.parametrize("text", [" Thank you.", " Okay.", " ok", " Thanks!", " Thank you very much.", " Bye."])
def test_real_short_reply_is_kept(monkeypatch, caplog, text):
    stt, seen = make_stt(monkeypatch, [seg(text)])
    with caplog.at_level(logging.INFO, logger="cellmate.stt"):
        assert stt.transcribe(LOUD, SR) == text.strip()
    assert stt.last_drop is None
    assert seen["no_speech_threshold"] == 0.6  # Whisper's own check stays on
    s = stt.last_scores
    assert s["no_speech_prob"] == 0.05 and s["avg_logprob"] == -0.3 and abs(s["loudness_db"] + 20) < 1
    kept = [r.getMessage() for r in caplog.records if "short reply kept" in r.getMessage()]
    assert len(kept) == 1 and "no_speech_prob 0.05" in kept[0] and "avg_logprob -0.30" in kept[0]
    assert "dBFS" in kept[0] and "0.80 s of audio" in kept[0]
    words = text.strip().lower().rstrip(".!")
    assert all(words not in r.getMessage().lower() for r in caplog.records)


@pytest.mark.parametrize("segment,audio,why", [
    (seg(" Thank you.", no_speech_prob=0.55), LOUD, "no_speech_prob too high"),
    (seg(" Thank you.", avg_logprob=-1.2), LOUD, "avg_logprob too low"),
    (seg(" Thank you."), QUIET, "too quiet"),
    (types.SimpleNamespace(text=" Thank you."), LOUD, "no no_speech_prob"),  # no scores: drop
])
def test_stock_phrase_with_poor_scores_is_dropped(monkeypatch, segment, audio, why):
    stt, _ = make_stt(monkeypatch, [segment])
    assert stt.transcribe(audio, SR) == ""
    assert stt.last_drop.startswith("only a stock phrase Whisper invents on noise")
    assert why in stt.last_drop
    assert "thank" not in stt.last_drop.lower()


def test_thresholds_are_configurable(monkeypatch):
    stt, _ = make_stt(monkeypatch, [seg(" Okay.")], keep_short_min_db=-15.0)
    assert stt.transcribe(LOUD, SR) == "" and "too quiet" in stt.last_drop
    stt, _ = make_stt(monkeypatch, [seg(" Okay.")], keep_short_min_db=-50.0)
    assert stt.transcribe(QUIET, SR) == "Okay."


def test_no_segments_is_dropped_with_reason_and_scores(monkeypatch):
    stt, _ = make_stt(monkeypatch, [])
    assert stt.transcribe(QUIET, SR) == ""
    assert stt.last_drop == "Whisper judged it not speech"
    assert stt.last_scores["no_speech_prob"] is None and abs(stt.last_scores["loudness_db"] + 45) < 1
    assert stt.last_scores["duration_s"] == pytest.approx(0.8)


def test_ordinary_text_is_kept_whatever_the_scores(monkeypatch):
    stt, _ = make_stt(monkeypatch, [seg(" Okay, I think", no_speech_prob=0.5, avg_logprob=-0.9),
                                    seg(" that's fine.", no_speech_prob=0.1, avg_logprob=-0.2, tokens=range(9))])
    assert stt.transcribe(QUIET, SR) == "Okay, I think that's fine."
    assert stt.last_drop is None
    assert stt.last_scores["no_speech_prob"] == 0.5  # max over segments
    assert stt.last_scores["avg_logprob"] == pytest.approx((-0.9 * 3 - 0.2 * 9) / 12)  # token-weighted
    assert "loudness_db" not in stt.last_scores  # not measured when nothing needs deciding


def test_no_word_markers_are_always_dropped(monkeypatch):
    stt, _ = make_stt(monkeypatch, [seg(" [BLANK_AUDIO]")])
    assert stt.transcribe(LOUD, SR) == "" and stt.last_drop == "only a no-speech marker"


def test_format_scores_is_numbers_only():
    from cellmate.stt import format_scores

    assert format_scores({"no_speech_prob": 0.72, "avg_logprob": -1.1, "loudness_db": -48.04}) == (
        "no_speech_prob 0.72, avg_logprob -1.10, compression_ratio n/a, loudness -48.0 dBFS")
    assert format_scores(None) == "no scores"


def test_whisper_cpp_keeps_word_list_behaviour_and_logs_no_words(monkeypatch, caplog):
    import subprocess

    from cellmate.stt import WhisperCppSTT

    outputs = iter([" Thank you.\n", " Okay.\n"])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: types.SimpleNamespace(
        returncode=0, stdout=next(outputs), stderr=""))
    stt = WhisperCppSTT("whisper-cli", "m.bin")
    with caplog.at_level(logging.DEBUG):
        assert stt.transcribe(LOUD, SR) == ""
        assert stt.last_drop == "only a stock phrase Whisper invents on noise"
        assert stt.transcribe(LOUD, SR) == "Okay."  # not in its old list: unchanged
    assert all("thank" not in r.getMessage().lower() for r in caplog.records)


def test_config_defaults_load_from_shipped_toml():
    from cellmate.config import STTConfig, load_config
    from cellmate.stt import KEEP_SHORT_MAX_NO_SPEECH_PROB, KEEP_SHORT_MIN_DB, KEEP_SHORT_MIN_LOGPROB

    cfg = load_config(ROOT / "config" / "cellmate.toml")
    assert cfg.stt.keep_short_max_no_speech_prob == 0.4 == KEEP_SHORT_MAX_NO_SPEECH_PROB
    assert cfg.stt.keep_short_min_logprob == -0.8 == KEEP_SHORT_MIN_LOGPROB
    assert cfg.stt.keep_short_min_db == -35.0 == KEEP_SHORT_MIN_DB
    d = STTConfig()
    assert (d.keep_short_max_no_speech_prob, d.keep_short_min_logprob, d.keep_short_min_db) == (0.4, -0.8, -35.0)


def test_config_rejects_nonsense_thresholds(tmp_path):
    from cellmate.config import load_config

    p = tmp_path / "c.toml"
    p.write_text("[stt]\nkeep_short_max_no_speech_prob = 1.5\n")
    with pytest.raises(ValueError, match="keep_short_max_no_speech_prob"):
        load_config(p)


def test_make_stt_passes_thresholds(monkeypatch, tmp_path):
    from cellmate.config import Config
    from cellmate.stt import make_stt as real_make_stt

    model_dir = tmp_path / "w"
    model_dir.mkdir()
    (model_dir / "model.bin").write_bytes(b"")
    make_stt(monkeypatch, [])  # installs the fake faster_whisper
    cfg = Config()
    cfg.stt.model = str(model_dir)
    cfg.stt.keep_short_min_db = -30.0
    assert real_make_stt(cfg).keep_short_min_db == -30.0


# ---- through the phone ------------------------------------------------------
def _run_call(tmp_path, stt, utterance, until):
    from test_phone import FakeAudio, RecordingTTS  # tests/ is on sys.path (pytest prepend mode)

    from cellmate.app import Phone
    from cellmate.config import Config
    from cellmate.hardware import Inputs
    from cellmate.llm import EchoLLM
    from cellmate.memory import Memory

    cfg = Config()
    cfg.base_dir = ROOT
    llm = EchoLLM("Mm. Tell me more.")
    audio = FakeAudio([utterance])
    phone = Phone(cfg, Inputs(), audio, stt, llm, RecordingTTS(), Memory(tmp_path / "var"))
    phone.pick_up()
    for _ in range(150):
        if until(llm) and audio.listening.is_set():
            break
        time.sleep(0.02)
    phone.hang_up()
    return llm


def test_phone_kept_okay_reaches_the_conversation(monkeypatch, tmp_path, caplog):
    stt, _ = make_stt(monkeypatch, [seg(" Okay.")])

    def heard(llm):
        return any(m["role"] == "user" and "Okay." in m["content"] for call in llm.calls for m in call)

    with caplog.at_level(logging.INFO):
        llm = _run_call(tmp_path, stt, LOUD, heard)
    assert heard(llm)
    assert any("short reply kept" in r.getMessage() for r in caplog.records)
    assert not any("turn dropped" in r.getMessage() for r in caplog.records)


def test_phone_dropped_okay_logs_scores_never_words(monkeypatch, tmp_path, caplog):
    stt, _ = make_stt(monkeypatch, [seg(" Okay.", no_speech_prob=0.58, avg_logprob=-1.05)])
    done = threading.Event()

    class Handler(logging.Handler):
        def emit(self, record):
            if "turn dropped" in record.getMessage():
                done.set()

    h = Handler()
    logging.getLogger("cellmate.app").addHandler(h)
    try:
        with caplog.at_level(logging.INFO):
            llm = _run_call(tmp_path, stt, QUIET, lambda _llm: done.is_set())
    finally:
        logging.getLogger("cellmate.app").removeHandler(h)
    lines = [r.getMessage() for r in caplog.records if "turn dropped" in r.getMessage()]
    assert len(lines) == 1
    line = lines[0]
    assert line.startswith("turn dropped: only a stock phrase Whisper invents on noise (")
    assert "0.80 s of audio" in line and "stt " in line and " ms" in line
    assert "no_speech_prob 0.58" in line and "avg_logprob -1.05" in line and "loudness -45." in line
    assert all("okay" not in r.getMessage().lower() for r in caplog.records)
    assert not any(m["role"] == "user" and "Okay" in m["content"] for call in llm.calls for m in call)
