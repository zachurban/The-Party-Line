"""Configuration: one TOML file, typed dataclasses, sane defaults.

Every path in the config may be relative; it is resolved against the
directory the config file lives in, so a checkout works the same on a dev
laptop and on the NUC.
"""

from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    # Device name, part of one, "hw:CARD=<id>", or "default"; must be set (no silent fallback).
    input_device: str | int | None = None
    output_device: str | int | None = None
    output_sample_rate: int = 48000  # output stream rate; the voice is resampled once to it. 0 = voice's rate
    # Voice-activity endpointing
    vad_threshold_db: float = -42.0  # frames louder than this count as speech
    silence_to_end_s: float = 1.1  # this much trailing silence ends a turn
    mic_holdoff_s: float = 0.15  # ignore the mic this long after Cellmate stops speaking
    max_utterance_s: float = 45.0
    no_speech_timeout_s: float = 25.0  # nothing said for this long -> gentle prompt
    output_gain: float = 1.0
    dial_tone: bool = True  # historical setting name; enables the pickup sound


@dataclass
class STTConfig:
    backend: str = "faster-whisper"  # faster-whisper | whisper-cpp
    model: str = "base.en"  # faster-whisper size name OR a local model directory
    compute_type: str = "int8"
    threads: int = 4
    language: str = "en"
    whisper_cpp_bin: str = "whisper-cli"  # only for whisper-cpp backend
    whisper_cpp_model: str = "models/ggml-small.en.bin"
    # faster-whisper only: a stock phrase Whisper also invents on noise ("Thank you.",
    # "Okay.", "Bye.") is kept as a real reply only if all three hold (see cellmate/stt.py).
    keep_short_max_no_speech_prob: float = 0.4  # Whisper's no-speech probability must be below this
    keep_short_min_logprob: float = -0.8  # Whisper's mean token log-probability must be above this
    keep_short_min_db: float = -35.0  # loudest 0.3 s (after 100 Hz high-pass) must reach this dBFS


@dataclass
class LLMConfig:
    backend: str = "llama-server"  # llama-server | echo (testing)
    url: str = "http://127.0.0.1:8080"
    model: str = "cellmate"  # informational; llama-server serves one model
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 120  # everyday replies plus room to finish the sentence
    max_tokens_long: int = 220  # when a story or an explanation was asked for
    max_words: int = 45  # stop at the first sentence end after this many spoken words
    max_words_long: int = 90
    timeout_s: float = 90.0
    history_turns: int = 12  # deprecated: history is now budgeted in tokens (below)
    history_tokens: int = 6000  # trim long calls once the prompt + reply reach this (n_ctx is 8192)
    history_keep_tokens: int = 600  # recent turns kept after a trim (re-read once, ~15 s here)
    enable_thinking: bool | None = None  # None uses the server's chat-template default


@dataclass
class TTSConfig:
    backend: str = "kokoro"  # kokoro | piper | none
    # Piper
    voice: str = "models/en_US-lessac-medium.onnx"
    length_scale: float = 1.05  # >1 = slower, calmer speech
    sentence_gap_s: float = 0.03  # silence between sentences, after trimming the voice's own (0-0.05)
    sentence_pause_s: float | None = None  # deprecated alias for sentence_gap_s
    # Kokoro (kokoro-onnx)
    kokoro_model: str = "models/kokoro/kokoro-v1.0.int8.onnx"  # or models/kokoro/kokoro-v1.0.onnx (FP32)
    kokoro_voices: str = "models/kokoro/voices-v1.0.bin"
    kokoro_voice: str = "am_adam"
    kokoro_speed: float = 1.0  # 0.5-2.0
    onnx_intra_op_threads: int = 4
    onnx_inter_op_threads: int = 1
    onnx_allow_spinning: bool = False  # busy-wait threads steal CPU from the LLM


@dataclass
class MemoryConfig:
    # off       -> nothing about a conversation survives hang-up
    # summaries -> a short, encrypted summary of each session is kept
    mode: str = "summaries"
    data_dir: str = "var"
    max_summaries_in_prompt: int = 5


@dataclass
class SafetyConfig:
    region: str = "US"  # selects crisis resources in safety.py
    # Speak the AI disclosure at the start of every session (Utah HB 452 style)
    disclose_every_session: bool = True


@dataclass
class HardwareConfig:
    # console -> keyboard in a terminal (development)
    # serial  -> Raspberry Pi Pico running firmware/pico_hook (recommended)
    # always  -> no hook switch; one continuous session (bench testing)
    input: str = "console"
    serial_port: str = "/dev/ttyACM0"
    serial_baud: int = 115200
    wipe_hold_s: float = 5.0  # wipe button must be held this long


@dataclass
class PartyLineConfig:
    enabled: bool = False
    dial_timeout_s: float = 4.0


@dataclass
class OutsideLineConfig:
    handset_source: str = ""
    handset_sink: str = ""


@dataclass
class Config:
    persona_name: str = "Cellmate"
    system_prompt: str = "assets/system_prompt.md"
    log_level: str = "INFO"
    log_transcripts: bool = False  # never on in normal use
    audio: AudioConfig = field(default_factory=AudioConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    party_line: PartyLineConfig = field(default_factory=PartyLineConfig)
    OUTSIDE_LINE_ENABLED: bool = False
    outside_line: OutsideLineConfig = field(default_factory=OutsideLineConfig)
    base_dir: Path = field(default_factory=Path.cwd)
    opening_line: str = ""  # overrides the first-call greeting when set

    def path(self, p: str | Path) -> Path:
        """Resolve a config-relative path."""
        p = Path(p).expanduser()
        return p if p.is_absolute() else (self.base_dir / p)


def _apply(obj: Any, values: dict[str, Any], where: str) -> None:
    known = {f.name: f for f in fields(obj)}
    for key, val in values.items():
        if key not in known:
            raise ValueError(f"Unknown config key '{where}{key}'")
        cur = getattr(obj, key)
        if is_dataclass(cur):
            if not isinstance(val, dict):
                raise ValueError(f"'{where}{key}' must be a table")
            _apply(cur, val, f"{where}{key}.")
        else:
            setattr(obj, key, val)


def load_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    if path is None:
        return cfg
    path = Path(path).expanduser().resolve()
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    _apply(cfg, data, "")
    if not isinstance(cfg.OUTSIDE_LINE_ENABLED, bool):
        raise ValueError("OUTSIDE_LINE_ENABLED must be a boolean")
    if cfg.OUTSIDE_LINE_ENABLED and not cfg.party_line.enabled:
        raise ValueError("OUTSIDE_LINE_ENABLED requires party_line.enabled")
    cfg.base_dir = path.parent.parent if path.parent.name == "config" else path.parent
    if not 0 < cfg.party_line.dial_timeout_s < float("inf"):
        raise ValueError("party_line.dial_timeout_s must be finite and positive")
    if cfg.memory.mode not in {"off", "summaries"}:
        raise ValueError("memory.mode must be 'off' or 'summaries'")
    if not 0.0 <= cfg.stt.keep_short_max_no_speech_prob <= 1.0:
        raise ValueError("stt.keep_short_max_no_speech_prob must be between 0 and 1")
    if cfg.stt.keep_short_min_logprob > 0 or cfg.stt.keep_short_min_db > 0:
        raise ValueError("stt.keep_short_min_logprob and stt.keep_short_min_db must be 0 or below")
    if cfg.tts.sentence_pause_s is not None:
        log.warning("tts.sentence_pause_s is deprecated; use tts.sentence_gap_s (recommended 0-0.05)")
        cfg.tts.sentence_gap_s = cfg.tts.sentence_pause_s
    if not 0.0 <= cfg.tts.sentence_gap_s <= 1.0:
        raise ValueError("tts.sentence_gap_s must be between 0 and 1 second (0-0.05 recommended)")
    return cfg
