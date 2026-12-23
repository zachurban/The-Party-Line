"""Earpiece volume, by voice: "volume up" / "volume down" step the handset's own playback control.

The POP Phone has a hardware volume (ALSA mixer control "PCM"). Turning that up is
clean, unlike boosting the samples, which are already near full scale. The level
is kept in the memory directory (volume.json, not private) and re-applied at start-up.
The card is found by name, since its number can change between boots.

amixer comes with alsa-utils, which pi_install.sh installs. The service user is in
the audio group, so no root is needed.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)

STATE_FILE = "volume.json"
COMMAND = re.compile(
    r"\s*(?:(?:please\s+)?(?:turn\s+(?:the\s+)?)?volume\s+(?P<dir>up|down)(?:,?\s+please)?"
    r"|(?P<word>louder|softer|quieter)(?:,?\s+please)?)[.!?,…]*\s*",
    re.IGNORECASE,
)


def command(text: str) -> int:
    """+1 for "volume up" / "louder", -1 for "volume down" / "softer", 0 otherwise (whole utterance only)."""
    m = COMMAND.fullmatch(text or "")
    if not m:
        return 0
    word = (m.group("dir") or m.group("word") or "").lower()
    return 1 if word in ("up", "louder") else -1


class Volume:
    def __init__(self, cfg, data_dir: Path, run=subprocess.run, cards: Path = Path("/proc/asound/cards")):
        self.cfg = cfg  # AudioCfg
        self.state = Path(data_dir) / STATE_FILE
        self.run = run
        self.card = self._find_card(cards)

    def _find_card(self, cards: Path) -> str | None:
        try:
            text = cards.read_text()
        except OSError:
            return None
        for line in text.splitlines():
            m = re.match(r"\s*(\d+)\s+\[[^]]*\]:\s*(.*)", line)
            if m and self.cfg.device.lower() in m.group(2).lower():
                return m.group(1)
        return None

    @property
    def available(self) -> bool:
        return bool(self.cfg.volume_control) and self.card is not None

    def _amixer(self, *args: str) -> str:
        out = self.run(["amixer", "-c", self.card, *args], capture_output=True, text=True, timeout=5, check=True)
        return out.stdout

    def level_db(self) -> float | None:
        m = re.search(r"\[(-?\d+(?:\.\d+)?)dB\]", self._amixer("sget", self.cfg.volume_control))
        return float(m.group(1)) if m else None

    def set_db(self, db: float) -> float | None:
        db = min(self.cfg.volume_max_db, max(self.cfg.volume_min_db, db))
        self._amixer("sset", self.cfg.volume_control, "--", f"{db:.2f}dB")
        return self.level_db()

    def step(self, direction: int) -> tuple[float | None, bool]:
        """One step up (+1) or down (-1). Returns (new level in dB, whether it was already at the limit)."""
        before = self.level_db()
        if before is None:
            return None, False
        limit = self.cfg.volume_max_db if direction > 0 else self.cfg.volume_min_db
        if (direction > 0 and before >= limit - 0.5) or (direction < 0 and before <= limit + 0.5):
            return before, True
        after = self.set_db(before + direction * self.cfg.volume_step_db)
        self._save(after)
        log.info("volume %s: %.1f dB", "up" if direction > 0 else "down", after if after is not None else float("nan"))
        return after, False

    def apply_saved(self) -> None:
        """At start-up: put back the level chosen by voice, if there is one."""
        try:
            db = float(json.loads(self.state.read_text())["db"])
        except (OSError, ValueError, KeyError, TypeError):
            return
        level = self.set_db(db)
        log.info("volume restored: %.1f dB", level if level is not None else float("nan"))

    def _save(self, db: float | None) -> None:
        if db is None:
            return
        tmp = self.state.with_suffix(".tmp")
        tmp.write_text(json.dumps({"db": round(db, 2)}))
        tmp.replace(self.state)


def open_volume(cfg, data_dir: Path) -> Volume | None:
    """The handset's volume control, or None (with a log line) if it can't be used."""
    if not cfg.volume_control:
        return None
    vol = Volume(cfg, data_dir)
    if not vol.available:
        log.warning("no mixer for %r: voice volume is off", cfg.device)
        return None
    try:
        vol.apply_saved()
        if vol.level_db() is None:
            raise ValueError("no dB reading")
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        log.warning("handset volume control unavailable (%s): voice volume is off", type(e).__name__)
        return None
    return vol
