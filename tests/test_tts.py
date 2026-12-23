"""TTS backends. Inference is mocked; nothing is ever downloaded."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from cellmate.config import Config, load_config
from cellmate.tts import KokoroTTS, PiperTTS, make_tts, warm_up

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def fake_kokoro(monkeypatch, tmp_path):
    """Fake onnxruntime + kokoro_onnx + espeakng_loader; records sessions and calls."""
    rec = {"sessions": [], "creates": [], "telemetry_off": 0}

    class SessionOptions:
        def __init__(self):
            self.entries = {}

        def add_session_config_entry(self, k, v):
            self.entries[k] = v

    class InferenceSession:
        def __init__(self, path, sess_options=None, providers=None):
            rec["sessions"].append((path, sess_options, providers))

    rt = types.SimpleNamespace(
        SessionOptions=SessionOptions, InferenceSession=InferenceSession,
        ExecutionMode=types.SimpleNamespace(ORT_SEQUENTIAL="seq"),
        GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL="all"),
        disable_telemetry_events=lambda: rec.__setitem__("telemetry_off", rec["telemetry_off"] + 1))

    class Kokoro:
        sr = 24000

        @classmethod
        def from_session(cls, session, voices_path, espeak_config=None, vocab_config=None):
            rec["espeak"] = espeak_config
            return cls()

        def get_voices(self):
            return ["af_bella", "af_heart", "am_adam"]

        def create(self, text, voice, speed=1.0, lang="en-us", trim=True):
            rec["creates"].append((text, voice, speed, lang, trim))
            if text == "boom":
                raise RuntimeError("inference failed")
            return np.full(240, 0.1, np.float32), self.sr

    ko = types.SimpleNamespace(Kokoro=Kokoro, EspeakConfig=lambda lib_path, data_path: (lib_path, data_path))
    el = types.SimpleNamespace(get_library_path=lambda: "/x/libespeak-ng.so", get_data_path=lambda: "/x/data")
    monkeypatch.setitem(sys.modules, "onnxruntime", rt)
    monkeypatch.setitem(sys.modules, "kokoro_onnx", ko)
    monkeypatch.setitem(sys.modules, "espeakng_loader", el)
    (tmp_path / "m.onnx").write_bytes(b"x")
    (tmp_path / "v.bin").write_bytes(b"x")
    rec["model"], rec["voices"], rec["Kokoro"] = tmp_path / "m.onnx", tmp_path / "v.bin", Kokoro
    return rec


def _kokoro(rec, **kw):
    return KokoroTTS(str(rec["model"]), str(rec["voices"]), **kw)


def test_kokoro_builds_one_session_with_our_cpu_options(fake_kokoro):
    t = _kokoro(fake_kokoro, intra_op_threads=2)
    (path, so, providers), = fake_kokoro["sessions"]
    assert path == str(fake_kokoro["model"]) and providers == ["CPUExecutionProvider"]
    assert (so.intra_op_num_threads, so.inter_op_num_threads) == (2, 1)
    assert (so.execution_mode, so.graph_optimization_level) == ("seq", "all")
    assert so.entries == {"session.intra_op.allow_spinning": "0", "session.inter_op.allow_spinning": "0"}
    assert fake_kokoro["telemetry_off"] == 1
    assert fake_kokoro["espeak"] == ("/x/libespeak-ng.so", "/x/data")  # explicit local paths
    assert t.sample_rate == 24000


def test_kokoro_session_is_reused_across_syntheses(fake_kokoro):
    t = _kokoro(fake_kokoro, voice="af_bella", speed=0.95)
    for s in ["One.", "Two.", "Three."]:
        out = t.synthesize(s)
        assert out.dtype == np.float32 and out.size == 240
    assert len(fake_kokoro["sessions"]) == 1
    assert [c[1:] for c in fake_kokoro["creates"]] == [("af_bella", 0.95, "en-us", True)] * 3


def test_warm_up_synthesises_and_discards(fake_kokoro):
    t = _kokoro(fake_kokoro)
    assert warm_up(t) is None
    assert len(fake_kokoro["creates"]) == 2


@pytest.mark.parametrize("missing", ["model", "voices"])
def test_missing_kokoro_file_names_the_provisioning_script(fake_kokoro, missing):
    fake_kokoro[missing].unlink()
    with pytest.raises(FileNotFoundError, match="download_models.sh"):
        _kokoro(fake_kokoro)
    assert fake_kokoro["sessions"] == []  # nothing loaded, nothing fetched


def test_invalid_voice_lists_the_available_ones(fake_kokoro):
    with pytest.raises(ValueError, match="af_bella, af_heart, am_adam"):
        _kokoro(fake_kokoro, voice="af_nobody")


def test_speed_out_of_range(fake_kokoro):
    with pytest.raises(ValueError, match="0.5 and 2.0"):
        _kokoro(fake_kokoro, speed=3.0)


def test_wrong_sample_rate_is_an_error(fake_kokoro):
    t = _kokoro(fake_kokoro)
    fake_kokoro["Kokoro"].sr = 22050
    with pytest.raises(RuntimeError, match="22050"):
        t.synthesize("Hi.")


def test_synthesis_failure_propagates(fake_kokoro):
    with pytest.raises(RuntimeError):
        _kokoro(fake_kokoro).synthesize("boom")


def _cfg(tmp_path, backend):
    cfg = Config()
    cfg.base_dir = tmp_path
    cfg.tts.backend = backend
    cfg.tts.kokoro_model, cfg.tts.kokoro_voices = "m.onnx", "v.bin"
    return cfg


def test_make_tts_selects_kokoro(fake_kokoro, tmp_path):
    assert isinstance(make_tts(_cfg(tmp_path, "kokoro")), KokoroTTS)


def test_make_tts_selects_piper_fallback(monkeypatch, tmp_path):
    class Voice:
        config = types.SimpleNamespace(sample_rate=22050)

        @staticmethod
        def load(path):
            return Voice()

    monkeypatch.setitem(sys.modules, "piper", types.SimpleNamespace(PiperVoice=Voice))
    monkeypatch.setitem(sys.modules, "piper.config", types.SimpleNamespace(SynthesisConfig=lambda **k: k))
    cfg = _cfg(tmp_path, "piper")
    cfg.tts.voice = "p.onnx"
    (tmp_path / "p.onnx").write_bytes(b"x")
    (tmp_path / "p.onnx.json").write_text("{}")
    t = make_tts(cfg)
    assert isinstance(t, PiperTTS) and t.sample_rate == 22050


def test_kokoro_failure_never_falls_back_to_piper(fake_kokoro, tmp_path):
    fake_kokoro["voices"].unlink()
    with pytest.raises(FileNotFoundError):
        make_tts(_cfg(tmp_path, "kokoro"))


def test_unknown_backend(tmp_path):
    with pytest.raises(ValueError, match="kokoro"):
        make_tts(_cfg(tmp_path, "espeak"))


def test_shipped_config_has_all_kokoro_keys():
    t = load_config(ROOT / "config" / "cellmate.toml").tts
    assert t.backend in {"kokoro", "piper"}
    assert t.kokoro_model.endswith(".onnx") and t.kokoro_voices.endswith(".bin")
    assert (t.onnx_inter_op_threads, t.onnx_allow_spinning) == (1, False)


# ---- optional integration test with the real local assets ---------------------
_MODEL = ROOT / "models" / "kokoro" / "kokoro-v1.0.onnx"
_VOICES = ROOT / "models" / "kokoro" / "voices-v1.0.bin"


@pytest.mark.skipif(not (_MODEL.is_file() and _VOICES.is_file()), reason="Kokoro assets not provisioned")
def test_real_kokoro_synthesises_24khz_speech():
    pytest.importorskip("kokoro_onnx")
    t = KokoroTTS(str(_MODEL), str(_VOICES), voice="af_heart")
    y = t.synthesize("Hello, it's good to hear from you.")
    assert t.sample_rate == 24000 and y.dtype == np.float32
    assert 1.0 < len(y) / 24000 < 3.5 and 0.05 < np.abs(y).max() <= 1.0


def test_phonemizer_env_is_pinned_to_the_bundled_espeak(fake_kokoro, monkeypatch):
    monkeypatch.setenv("PHONEMIZER_ESPEAK_LIBRARY", "/somewhere/else/libespeak.so")
    _kokoro(fake_kokoro)
    import os

    assert os.environ["PHONEMIZER_ESPEAK_LIBRARY"] == "/x/libespeak-ng.so"
    assert os.environ["PHONEMIZER_ESPEAK_DATA_PATH"] == "/x/data"


def test_shipped_config_selects_piper_and_preserves_the_kokoro_voice_settings():
    t = load_config(ROOT / "config" / "cellmate.toml").tts
    assert t.backend == "piper"
    assert t.kokoro_model == "models/kokoro/kokoro-v1.0.int8.onnx"
    assert (t.kokoro_voice, t.kokoro_speed, t.onnx_intra_op_threads) == ("am_adam", 1.0, 4)
    assert t.voice.endswith("en_US-lessac-high.onnx")
    d = Config().tts
    assert (d.backend, d.kokoro_voice, d.onnx_intra_op_threads) == ("kokoro", "am_adam", 4)


def test_phonemizer_backend_is_created_once_and_reused(fake_kokoro, monkeypatch):
    made = []

    class Backend:
        def __init__(self, lang, **kw):
            made.append((lang, kw))

        def phonemize(self, texts):
            return [t.upper() + " !" for t in texts]

    monkeypatch.setitem(sys.modules, "phonemizer.backend", types.SimpleNamespace(EspeakBackend=Backend))
    import threading

    monkeypatch.setitem(sys.modules, "kokoro_onnx.tokenizer", types.SimpleNamespace(_espeak_lock=threading.Lock()))
    fake_kokoro["Kokoro"].tokenizer = types.SimpleNamespace(vocab=set("ABCDEFGHIJKLMNOPQRSTUVWXYZ !"))
    sys.modules["kokoro_onnx"].tokenizer = sys.modules["kokoro_onnx.tokenizer"]
    t = _kokoro(fake_kokoro)
    for s in ["hi there", "  ok  ", "again"]:
        out = t.kokoro.tokenizer.phonemize(s)
    assert out == "AGAIN !"
    assert made == [("en-us", {"preserve_punctuation": True, "with_stress": True})]


@pytest.mark.skipif(not (_MODEL.is_file() and _VOICES.is_file()), reason="Kokoro assets not provisioned")
def test_real_reused_phonemizer_matches_kokoro_onnx():
    pytest.importorskip("kokoro_onnx")
    import espeakng_loader
    from kokoro_onnx.config import EspeakConfig
    from kokoro_onnx.tokenizer import Tokenizer

    ref = Tokenizer(EspeakConfig(lib_path=espeakng_loader.get_library_path(), data_path=espeakng_loader.get_data_path()))
    t = KokoroTTS(str(_MODEL), str(_VOICES), voice="am_adam")
    for s in ["Oh, that sounds like a long day.", "Dr. Smith said 3.5 mg... maybe.", "Hi!"]:
        assert t.kokoro.tokenizer.phonemize(s) == ref.phonemize(s)
