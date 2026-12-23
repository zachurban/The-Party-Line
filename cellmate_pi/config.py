"""Settings for the Pi build, read from config/pi.toml."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "pi.toml"


class ConfigError(Exception):
    pass


@dataclass
class OpenAICfg:
    model: str = "gpt-realtime-2.1"
    url: str = "wss://api.openai.com/v1/realtime"
    api_key_env: str = "OPENAI_API_KEY"
    turn_detection: str = "semantic_vad"  # or "server_vad"
    eagerness: str = "auto"  # semantic_vad: low, medium, high or auto
    silence_duration_ms: int = 600  # server_vad only
    noise_reduction: str = "near_field"  # "" turns it off
    # "" turns off transcription, so the spoken erase/forget commands can't be heard; to stay safe, no call notes
    # or rumors are saved either.
    transcribe_model: str = "gpt-4o-mini-transcribe"
    connect_timeout_s: float = 10.0


@dataclass
class AudioCfg:
    ambience: float = 0.0
    device: str = "POP Phone"  # part of the sound device's name
    sample_rate: int = 48000  # must be a multiple of 24000
    output_gain: float = 1.0
    tone_level: float = 0.12  # dial tone, ringback and the rest
    half_duplex: bool = False  # mute the mic while the voice plays (if it interrupts itself)
    holdoff_s: float = 0.25  # half_duplex: keep the mic muted this long afterwards
    # "volume up" / "volume down" by voice step the handset's own mixer (cellmate_pi/volume.py)
    volume_control: str = "PCM"  # the handset's playback mixer control; "" turns voice volume off
    volume_step_db: float = 3.0
    volume_min_db: float = -24.0  # the POP Phone's range is about -28 to -1 dB
    volume_max_db: float = -1.0


@dataclass
class GpioCfg:
    # BCM GPIO numbers, not physical pin numbers.
    hook_pin: int = 17
    hook_closed_means_off_hook: bool = True
    dial_pulse_pin: int = 27
    dial_off_normal_pin: int = 22
    wipe_pin: int = -1  # -1 = no wipe button
    wipe_hold_s: float = 5.0
    hook_debounce_ms: int = 30
    dial_debounce_ms: int = 8
    dial_timeout_ms: int = 300


@dataclass
class PartyLineCfg:
    living_seven: bool = False
    time_line: bool = False  # dial 7, then a year (cellmate_pi/timeline.py)
    world_tokens: int = 700
    local_operator: bool = True
    enabled: bool = True
    dial_timeout_s: float = 4.0  # no digit dialed in this time: Cellmate answers
    ring_min_s: float = 1.0  # ringback plays at least this long before the greeting
    wake_call: bool = False  # after start-up stay silent until the hook switch is pressed once; then Cellmate calls
    wake_ring_s: float = 60.0  # how long that call rings before giving up
    creator: bool = False  # the running joke about the phone's builder, from config/creator.toml, on dials 1-6


@dataclass
class CallCfg:
    idle_hangup_s: float = 120.0  # nobody has spoken for this long: the far end hangs up
    max_minutes: float = 30.0


@dataclass
class MemoryCfg:
    save_summaries: bool = True
    send_prior: bool = True
    share_name: bool = False
    retention_days: int = 0
    mode: str = "summaries"  # "off" = nothing survives hang-up
    data_dir: str = "var"
    max_summaries_in_prompt: int = 5


@dataclass
class ChismeCfg:
    enabled: bool = False  # gossip between the Party Line characters (cellmate_pi/chisme_engine.py)
    model: str = "gpt-4o-mini"  # post-call rumor extraction and the daily off-screen drama (JSON mode)
    url: str = "https://api.openai.com/v1/chat/completions"
    timeout_s: float = 20.0
    max_rumors_in_prompt: int = 2  # unheard rumors handed to a character when dialed
    crossed_wires_turns: int = 6  # dial 8: extra turns of argument while the caller stays silent


@dataclass
class CallbackCfg:
    enabled: bool = False
    unsolicited: bool = False
    do_not_disturb: bool = False
    quiet_start: int = 20
    quiet_end: int = 9
    daily_max: int = 1
    delay_minutes: int = 30
    interval_minutes: int = 120
    expire_hours: int = 24
    personal: bool = False


@dataclass
class Config:
    diagnostics_s: int = 0
    stop_on_critical: bool = False
    battery_path: str = ""
    low_percent: int = 20
    critical_percent: int = 8
    callbacks: CallbackCfg = field(default_factory=CallbackCfg)
    persona_name: str = "Cellmate"
    system_prompt: str = "assets/system_prompt.md"
    log_level: str = "INFO"
    openai: OpenAICfg = field(default_factory=OpenAICfg)
    audio: AudioCfg = field(default_factory=AudioCfg)
    gpio: GpioCfg = field(default_factory=GpioCfg)
    party_line: PartyLineCfg = field(default_factory=PartyLineCfg)
    call: CallCfg = field(default_factory=CallCfg)
    memory: MemoryCfg = field(default_factory=MemoryCfg)
    chisme: ChismeCfg = field(default_factory=ChismeCfg)
    voices: dict[str, str] = field(default_factory=dict)

    def path(self, p: str | Path) -> Path:
        p = Path(p)
        return p if p.is_absolute() else ROOT / p

    @property
    def api_key(self) -> str:
        return os.environ.get(self.openai.api_key_env, "").strip()


_SECTIONS = {
    "callbacks": CallbackCfg,
    "openai": OpenAICfg,
    "audio": AudioCfg,
    "gpio": GpioCfg,
    "party_line": PartyLineCfg,
    "call": CallCfg,
    "memory": MemoryCfg,
    "chisme": ChismeCfg,
}


def _build(cls, data: dict, where: str):
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ConfigError(f"Unknown setting(s) in {where}: {', '.join(sorted(unknown))}")
    return cls(**data)


def load(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"Can't read {path}: {e}") from e
    kwargs = {}
    for key, value in raw.items():
        if key in _SECTIONS:
            kwargs[key] = _build(_SECTIONS[key], value, f"[{key}]")
        elif key == "voices":
            kwargs[key] = {str(k): str(v) for k, v in value.items()}
        else:
            kwargs[key] = value
    cfg = _build(Config, kwargs, "the top level")
    if not 0 <= cfg.critical_percent < cfg.low_percent <= 100:
        raise ConfigError("invalid battery thresholds")
    if cfg.party_line.time_line and cfg.party_line.living_seven:
        raise ConfigError("party_line.time_line and living_seven both use dial 7; turn one off")
    c = cfg.callbacks
    if not (
        0 <= c.quiet_start <= 23
        and 0 <= c.quiet_end <= 23
        and c.interval_minutes >= 1
        and min(c.delay_minutes, c.daily_max, c.expire_hours, cfg.memory.retention_days) >= 0
    ):
        raise ConfigError("invalid schedule or retention")
    a = cfg.audio
    if a.volume_control and not (a.volume_step_db > 0 and a.volume_min_db < a.volume_max_db):
        raise ConfigError("audio.volume_step_db must be positive and volume_min_db below volume_max_db")
    if cfg.audio.sample_rate % 24000:
        raise ConfigError("audio.sample_rate must be a multiple of 24000 (48000 for the POP Phone)")
    if cfg.memory.mode not in ("summaries", "off"):
        raise ConfigError('memory.mode must be "summaries" or "off"')
    if cfg.openai.turn_detection not in ("semantic_vad", "server_vad"):
        raise ConfigError('openai.turn_detection must be "semantic_vad" or "server_vad"')
    return cfg
