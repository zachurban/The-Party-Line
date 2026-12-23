"""Speech-to-text backends. Both run fully offline once models are on disk."""

from __future__ import annotations

import logging
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Protocol

import numpy as np

from .audio import HighPass, rms_db

log = logging.getLogger(__name__)

# Output that holds no words at all. Always dropped.
_NO_WORDS = {"", ".", "[blank_audio]", "(silence)", "[silence]", "[music]"}

# Stock phrases Whisper invents on silence and noise -- which are also things people
# really say ("Thank you.", "Okay."). faster-whisper does not drop these outright: it
# keeps one when Whisper's own scores and the loudness of the audio say it was real
# speech (see FasterWhisperSTT._short_reply_failures). Matched lower-cased, with
# trailing punctuation removed.
_STOCK_PHRASES = {
    "you", "thank you", "thanks for watching", "thank you for watching", "bye",
    "okay", "ok", "thanks", "thank you very much",
}

# whisper.cpp gives no scores, so it keeps the old rule: drop these exact phrases.
_WHISPER_CPP_DROPS = _NO_WORDS | {"you", "thank you.", "thanks for watching!", "thank you for watching.", "bye."}

# A stock phrase is kept as a real reply only if ALL of these hold. Defaults are
# conservative; override with stt.keep_short_* in config/cellmate.toml.
#   no_speech_prob (max over segments) < KEEP_SHORT_MAX_NO_SPEECH_PROB
#       Whisper itself only skips a segment above 0.6 *with* poor confidence; phrases it
#       invents on noise usually sit near or above that, clear speech near 0.
#   avg_logprob (token-weighted mean over segments) > KEEP_SHORT_MIN_LOGPROB
#       Clear short words decode around -0.1 to -0.5; inventions on noise near -1 or worse.
#   loudness (dBFS RMS of the loudest LOUDNESS_WINDOW_S, after the endpointer's 100 Hz
#   high-pass) >= KEEP_SHORT_MIN_DB
#       7 dB above the default speech threshold (-42), so hiss or rumble that only just
#       tripped the endpointer does not pass, while a voice into a handset (about -30 to
#       -15) does.
# A missing score counts as a failure.
KEEP_SHORT_MAX_NO_SPEECH_PROB = 0.4
KEEP_SHORT_MIN_LOGPROB = -0.8
KEEP_SHORT_MIN_DB = -35.0
LOUDNESS_WINDOW_S = 0.3
LOUDNESS_HIGHPASS_HZ = 100.0  # the filter the endpointer uses for its speech/silence decision

NO_SPEECH_PROB = 0.6  # Whisper skips a segment as non-speech above this (and avg_logprob < -1)

STOCK_PHRASE_DROP = "only a stock phrase Whisper invents on noise"


class STT(Protocol):
    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str: ...


def _norm(text: str) -> str:
    return " ".join(text.split())


def _phrase_key(text: str) -> str:
    return text.lower().rstrip(".!?, ")


def _clean(text: str) -> str:
    """whisper.cpp rule: drop no-word output and the exact stock phrases."""
    text = _norm(text)
    return "" if text.lower() in _WHISPER_CPP_DROPS else text


def _drop_reason(raw: str) -> str:
    """Why a transcript came out empty. Describes, never quotes, what was heard."""
    return STOCK_PHRASE_DROP if raw.strip() else "empty transcript"


def peak_loudness_db(audio: np.ndarray, sample_rate: int, window_s: float = LOUDNESS_WINDOW_S,
                     highpass_hz: float = LOUDNESS_HIGHPASS_HZ) -> float:
    """dBFS RMS of the loudest ``window_s`` of ``audio``, after the endpointer's high-pass.

    The whole utterance is used if it is shorter than the window.
    """
    if audio.size == 0:
        return rms_db(np.zeros(1, np.float32))
    if highpass_hz > 0:
        x = HighPass(highpass_hz, sample_rate)(audio)
    else:
        x = audio.astype(np.float32) / (32768.0 if audio.dtype == np.int16 else 1.0)
    n = max(1, min(len(x), round(window_s * sample_rate)))
    sq = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    best = max(float(np.max(sq[n:] - sq[:-n])), 0.0) / n
    return 20.0 * float(np.log10(np.sqrt(best) + 1e-10))


def format_scores(scores: dict | None) -> str:
    """The numbers behind a decision, for log lines. Numbers only -- never words."""
    if not scores:
        return "no scores"

    def f(key: str, fmt: str) -> str:
        v = scores.get(key)
        return "n/a" if v is None else format(v, fmt)

    return (f"no_speech_prob {f('no_speech_prob', '.2f')}, avg_logprob {f('avg_logprob', '.2f')}, "
            f"compression_ratio {f('compression_ratio', '.2f')}, loudness {f('loudness_db', '.1f')} dBFS")


def _segment_scores(segments: list) -> dict:
    """Max no_speech_prob, token-weighted mean avg_logprob, max compression_ratio. None if missing."""
    def all_of(name):
        vals = [getattr(s, name, None) for s in segments]
        return None if not vals or any(v is None for v in vals) else [float(v) for v in vals]

    nsp, lp, cr = all_of("no_speech_prob"), all_of("avg_logprob"), all_of("compression_ratio")
    mean_lp = None
    if lp is not None:
        w = [max(1, len(getattr(s, "tokens", None) or ())) for s in segments]
        mean_lp = sum(a * b for a, b in zip(lp, w, strict=True)) / sum(w)
    return {"no_speech_prob": max(nsp) if nsp else None, "avg_logprob": mean_lp,
            "compression_ratio": max(cr) if cr else None}


class FasterWhisperSTT:
    def __init__(self, model: str, compute_type: str = "int8", threads: int = 4, language: str = "en",
                 download_root: str | None = None,
                 keep_short_max_no_speech_prob: float = KEEP_SHORT_MAX_NO_SPEECH_PROB,
                 keep_short_min_logprob: float = KEEP_SHORT_MIN_LOGPROB,
                 keep_short_min_db: float = KEEP_SHORT_MIN_DB):
        from faster_whisper import WhisperModel  # noqa: PLC0415

        self.model = WhisperModel(model, device="cpu", compute_type=compute_type, cpu_threads=threads,
                                  download_root=download_root, local_files_only=True)
        self.language = language
        self.keep_short_max_no_speech_prob = keep_short_max_no_speech_prob
        self.keep_short_min_logprob = keep_short_min_logprob
        self.keep_short_min_db = keep_short_min_db
        self.last_drop: str | None = None  # reason the last transcript was empty (no words, ever)
        # Numbers behind the last decision: no_speech_prob, avg_logprob, compression_ratio,
        # duration_s, and loudness_db (measured only when a drop/keep decision needs it).
        self.last_scores: dict = {}

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        self.last_drop = None
        self.last_scores = {"duration_s": audio.size / sample_rate if sample_rate else 0.0}
        if audio.size == 0:
            return ""
        x = audio.astype(np.float32) / 32768.0 if audio.dtype == np.int16 else audio.astype(np.float32)
        if sample_rate != 16000:
            x = np.interp(np.linspace(0, len(x), int(len(x) * 16000 / sample_rate), endpoint=False),
                          np.arange(len(x)), x).astype(np.float32)
        # Cellmate's own endpointer has already cut the utterance, so Whisper's VAD pass is
        # redundant work; timestamps are never used. Both off saves time on every turn.
        # Keep Whisper's own no-speech check: without it, noise triggers its temperature
        # fallback, which can invent whole sentences.
        segments, _ = self.model.transcribe(
            x, language=self.language, beam_size=1, vad_filter=False, without_timestamps=True,
            condition_on_previous_text=False, no_speech_threshold=NO_SPEECH_PROB,
        )
        segments = list(segments)
        self.last_scores.update(_segment_scores(segments))
        text = _norm(" ".join(s.text.strip() for s in segments))
        if not segments:
            return self._drop("Whisper judged it not speech", audio, sample_rate)
        if text.lower() in _NO_WORDS:
            return self._drop("only a no-speech marker" if text else "empty transcript", audio, sample_rate)
        if _phrase_key(text) in _STOCK_PHRASES:
            self.last_scores["loudness_db"] = peak_loudness_db(audio, sample_rate)
            failed = self._short_reply_failures()
            if failed:
                return self._drop(f"{STOCK_PHRASE_DROP} ({', '.join(failed)})", audio, sample_rate)
            log.info("short reply kept: stock phrase with speech-like scores (%s; %.2f s of audio)",
                     format_scores(self.last_scores), self.last_scores["duration_s"])
        return text

    def _short_reply_failures(self) -> list[str]:
        s = self.last_scores
        nsp, lp, db = s.get("no_speech_prob"), s.get("avg_logprob"), s.get("loudness_db")
        failed = []
        if nsp is None or nsp >= self.keep_short_max_no_speech_prob:
            failed.append("no_speech_prob too high" if nsp is not None else "no no_speech_prob")
        if lp is None or lp <= self.keep_short_min_logprob:
            failed.append("avg_logprob too low" if lp is not None else "no avg_logprob")
        if db is None or db < self.keep_short_min_db:
            failed.append("too quiet")
        return failed

    def _drop(self, reason: str, audio: np.ndarray, sample_rate: int) -> str:
        if self.last_scores.get("loudness_db") is None:
            self.last_scores["loudness_db"] = peak_loudness_db(audio, sample_rate)
        self.last_drop = reason
        return ""


class WhisperCppSTT:
    """Shells out to whisper.cpp's ``whisper-cli``. Useful if you already built it.

    whisper-cli's plain output carries no scores, so stock phrases are dropped by
    word list as before. Only the reason is ever logged, never what was heard.
    """

    def __init__(self, binary: str, model: str, threads: int = 4, language: str = "en"):
        self.binary, self.model, self.threads, self.language = binary, model, threads, language
        self.last_drop: str | None = None
        self.last_scores: dict = {}

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        self.last_scores = {"duration_s": audio.size / sample_rate if sample_rate else 0.0}
        if audio.size == 0:
            return ""
        with tempfile.NamedTemporaryFile(suffix=".wav", dir="/dev/shm" if Path("/dev/shm").exists() else None) as tmp:
            with wave.open(tmp.name, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sample_rate)
                w.writeframes(audio.astype(np.int16).tobytes())
            out = subprocess.run(
                [self.binary, "-m", self.model, "-t", str(self.threads), "-l", self.language,
                 "-nt", "-np", "-f", tmp.name],
                capture_output=True, text=True, timeout=120, check=False,
            )
        if out.returncode != 0:
            log.error("whisper-cli failed (exit %d)", out.returncode)  # stderr may echo the transcript
            self.last_drop = "whisper-cli failed"
            return ""
        text = _clean(out.stdout)
        self.last_drop = None if text else _drop_reason(out.stdout)
        return text


def local_whisper_dir(name_or_path: str, cache_dir: Path) -> Path:
    """Resolve a faster-whisper size name (e.g. "base.en") to its downloaded folder.

    Accepts a folder path as-is. Never downloads: a missing model is an error that
    names the script to fetch it, run once while online.
    """
    p = Path(name_or_path).expanduser()
    if (p / "model.bin").exists():
        return p
    for repo in (f"models--Systran--faster-whisper-{name_or_path}",
                 f"models--Systran--faster-distil-whisper-{name_or_path.removeprefix('distil-')}"):
        snaps = cache_dir / repo / "snapshots"
        ref = cache_dir / repo / "refs" / "main"
        if ref.exists() and (snaps / ref.read_text().strip() / "model.bin").exists():
            return snaps / ref.read_text().strip()
        found = sorted(snaps.glob("*/model.bin"))
        if found:
            return found[-1].parent
    raise FileNotFoundError(
        f"Whisper model '{name_or_path}' is not in {cache_dir}. While online, run: "
        f"WHISPER={name_or_path} ./scripts/download_models.sh")


def make_stt(cfg) -> STT:
    c = cfg.stt
    if c.backend == "faster-whisper":
        model = local_whisper_dir(str(cfg.path(c.model)) if cfg.path(c.model).exists() else c.model,
                                  cfg.path("models/whisper"))
        return FasterWhisperSTT(str(model), c.compute_type, c.threads, c.language,
                                keep_short_max_no_speech_prob=c.keep_short_max_no_speech_prob,
                                keep_short_min_logprob=c.keep_short_min_logprob,
                                keep_short_min_db=c.keep_short_min_db)
    if c.backend == "whisper-cpp":
        return WhisperCppSTT(c.whisper_cpp_bin, str(cfg.path(c.whisper_cpp_model)), c.threads, c.language)
    raise ValueError(f"Unknown stt.backend '{c.backend}'")
