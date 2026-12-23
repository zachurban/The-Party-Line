"""Text-to-speech backends: Kokoro (kokoro-onnx) and Piper. Both run offline on the CPU.

Select with ``tts.backend`` in config/cellmate.toml; switching needs only a restart.
Models are never downloaded here: a missing file is an error naming
scripts/download_models.sh, and a backend that fails to load is an error, never
a silent switch to the other voice.

Licences: Piper's maintained home is OHF-Voice/piper1-gpl (GPL-3.0); Cellmate
uses it as an ordinary pip dependency. kokoro-onnx is MIT; the Kokoro-82M
weights are Apache-2.0; espeak-ng (bundled by espeakng-loader, used for
phonemes) is GPL-3.0. If you distribute Cellmate bundled with these, review
those terms for the combined work.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)

PROVISION = "run ./scripts/download_models.sh while online"

# Discarded at startup so the first real reply doesn't pay for graph/phonemizer warm-up.
WARMUP_TEXTS = ("Hello.", "That sounds like it's been a really long day for you.")


class TTS(Protocol):
    sample_rate: int

    def synthesize(self, text: str) -> np.ndarray: ...


def warm_up(tts: TTS) -> None:
    """Synthesise a short and a typical sentence and throw the audio away."""
    for text in WARMUP_TEXTS:
        tts.synthesize(text)


class PiperTTS:
    def __init__(self, voice_path: str, length_scale: float = 1.0):
        from piper import PiperVoice  # noqa: PLC0415
        from piper.config import SynthesisConfig  # noqa: PLC0415

        p = Path(voice_path)
        if not p.exists() or not p.with_suffix(p.suffix + ".json").exists():
            raise FileNotFoundError(f"Piper voice {p} (and its .json) not found; {PROVISION}")
        self.voice = PiperVoice.load(voice_path)
        self.syn = SynthesisConfig(length_scale=length_scale)
        self.sample_rate = self.voice.config.sample_rate

    def synthesize(self, text: str) -> np.ndarray:
        chunks = [c.audio_float_array for c in self.voice.synthesize(text, syn_config=self.syn)]
        return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)


def kokoro_session_options(intra_op_threads: int, inter_op_threads: int = 1, allow_spinning: bool = False):
    """onnxruntime settings for Kokoro on a small CPU: sequential, fully optimised, no busy-wait."""
    import onnxruntime as rt  # noqa: PLC0415

    so = rt.SessionOptions()
    so.intra_op_num_threads = int(intra_op_threads)
    so.inter_op_num_threads = int(inter_op_threads)
    so.execution_mode = rt.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_ALL
    spin = "1" if allow_spinning else "0"
    so.add_session_config_entry("session.intra_op.allow_spinning", spin)
    so.add_session_config_entry("session.inter_op.allow_spinning", spin)
    return so


def _reuse_phonemizer_backend(kokoro) -> None:
    """kokoro-onnx calls phonemizer.phonemize() per sentence, which builds (and logs) a new espeak
    backend every time. Build one per language and reuse it; the phonemes are identical."""
    try:
        from kokoro_onnx import tokenizer as ktok  # noqa: PLC0415
        from phonemizer.backend import EspeakBackend  # noqa: PLC0415

        tok = kokoro.tokenizer
        lock = ktok._espeak_lock
    except (ImportError, AttributeError):
        log.debug("kokoro-onnx internals changed; keeping its own phonemizer calls")
        return
    backends: dict[str, object] = {}

    def phonemize(text: str, lang: str = "en-us", norm: bool = True) -> str:
        if norm:
            text = text.strip()
        with lock:  # espeak-ng is process-global; same lock kokoro-onnx uses
            b = backends.get(lang)
            if b is None:
                b = backends[lang] = EspeakBackend(lang, preserve_punctuation=True, with_stress=True)
            ph = b.phonemize([text])[0]
        return "".join(p for p in ph if p in tok.vocab).strip()

    tok.phonemize = phonemize


class KokoroTTS:
    """Kokoro-82M through kokoro-onnx, with one persistent onnxruntime session.

    The session is built here (not by kokoro-onnx) so its threading options are ours,
    and espeak-ng's library and data are passed as explicit local paths.
    """

    sample_rate = 24000  # Kokoro v1.0 output rate; checked against the first synthesis

    def __init__(self, model_path: str, voices_path: str, voice: str = "af_heart", speed: float = 1.0,
                 intra_op_threads: int = 2, inter_op_threads: int = 1, allow_spinning: bool = False,
                 lang: str = "en-us"):
        model, voices = Path(model_path), Path(voices_path)
        for what, p in (("Kokoro model", model), ("Kokoro voices file", voices)):
            if not p.is_file():
                raise FileNotFoundError(f"{what} {p} not found; {PROVISION}")
        if not 0.5 <= float(speed) <= 2.0:
            raise ValueError(f"tts.kokoro_speed must be between 0.5 and 2.0, got {speed}")

        import espeakng_loader  # noqa: PLC0415
        import onnxruntime as rt  # noqa: PLC0415
        from kokoro_onnx import EspeakConfig, Kokoro  # noqa: PLC0415

        # ORT_DISABLE_TELEMETRY is set in cellmate/__init__.py before onnxruntime loads; also use
        # the runtime switch where the build supports it.
        if hasattr(rt, "disable_telemetry_events"):
            rt.disable_telemetry_events()
        self.options = kokoro_session_options(intra_op_threads, inter_op_threads, allow_spinning)
        # Must be built from a file path: kokoro-onnx reads the session's model path.
        self.session = rt.InferenceSession(str(model), sess_options=self.options,
                                           providers=["CPUExecutionProvider"])
        lib, data = espeakng_loader.get_library_path(), espeakng_loader.get_data_path()
        # phonemizer lets these variables override the paths we pass; pin them to the bundled copy.
        os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = lib
        os.environ["PHONEMIZER_ESPEAK_DATA_PATH"] = data
        espeak = EspeakConfig(lib_path=lib, data_path=data)
        self.kokoro = Kokoro.from_session(self.session, str(voices), espeak_config=espeak)
        _reuse_phonemizer_backend(self.kokoro)
        self.voices = list(self.kokoro.get_voices())
        if voice not in self.voices:
            raise ValueError(f"Kokoro voice '{voice}' is not in {voices.name}. "
                             f"Available: {', '.join(self.voices)}")
        self.voice, self.speed, self.lang = voice, float(speed), lang

    def synthesize(self, text: str) -> np.ndarray:
        samples, sr = self.kokoro.create(text, voice=self.voice, speed=self.speed, lang=self.lang, trim=True)
        if sr != self.sample_rate:
            raise RuntimeError(f"Kokoro returned {sr} Hz audio, expected {self.sample_rate} Hz")
        return np.asarray(samples, dtype=np.float32)


class SilentTTS:
    """No-op voice for bench tests without a voice model."""

    sample_rate = 16000

    def synthesize(self, text: str) -> np.ndarray:
        return np.zeros(int(0.05 * len(text) * self.sample_rate), np.float32)


def make_tts(cfg) -> TTS:
    t = cfg.tts
    if t.backend == "kokoro":
        return KokoroTTS(str(cfg.path(t.kokoro_model)), str(cfg.path(t.kokoro_voices)), t.kokoro_voice,
                         t.kokoro_speed, t.onnx_intra_op_threads, t.onnx_inter_op_threads, t.onnx_allow_spinning)
    if t.backend == "piper":
        return PiperTTS(str(cfg.path(t.voice)), t.length_scale)
    if t.backend == "none":
        return SilentTTS()
    raise ValueError(f"Unknown tts.backend '{t.backend}' (use \"kokoro\" or \"piper\")")
