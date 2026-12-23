"""Per-turn latency marks. Logs durations only, never what was said.

A turn runs: the person stops talking -> the endpointer decides they're done
-> speech-to-text -> the model's first token -> the first speakable chunk ->
that chunk synthesised -> audio starts in the earpiece. Each stage below is
the gap between two consecutive marks, so the stages add up to ``total``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

log = logging.getLogger("cellmate.timing")

# (stage name, mark it starts at, mark it ends at)
STAGES = (
    ("eos_wait", "speech_end", "endpoint"),        # silence the endpointer waits for
    ("stt", "endpoint", "stt_done"),
    ("ttft", "stt_done", "first_token"),           # includes prompt processing
    ("first_sentence", "first_token", "first_chunk"),
    ("first_tts", "first_chunk", "tts_done"),
    ("audio_start", "tts_done", "audio_start"),    # callback, before the DAC
)


_SYS = Path("/sys")


def cpu_package_temp_c(sys_root: Path = _SYS) -> float | None:
    """CPU package temperature from the x86_pkg_temp thermal zone, or None if unavailable."""
    for zone in sorted((sys_root / "class" / "thermal").glob("thermal_zone*")):
        try:
            if (zone / "type").read_text().strip() == "x86_pkg_temp":
                return int((zone / "temp").read_text()) / 1000
        except (OSError, ValueError):
            continue
    return None


def throttle_events(sys_root: Path = _SYS) -> int | None:
    """Total core+package thermal-throttle events so far (all CPUs), or None if unavailable."""
    files = list((sys_root / "devices" / "system" / "cpu").glob("cpu*/thermal_throttle/*_throttle_count"))
    if not files:
        return None
    total = 0
    for f in files:
        try:
            total += int(f.read_text())
        except (OSError, ValueError):
            pass
    return total


class Thermal:
    """Adds CPU temperature and new throttle events since the previous turn to a TurnTimer."""

    def __init__(self, sys_root: Path = _SYS):
        self.sys_root = sys_root
        self._last = throttle_events(sys_root)

    def note(self, timer: TurnTimer) -> None:
        t = cpu_package_temp_c(self.sys_root)
        n = throttle_events(self.sys_root)
        extra = {}
        if t is not None:
            extra["temp_c"] = round(t)
        if n is not None and self._last is not None:
            extra["throttled"] = max(0, n - self._last)
        self._last = n
        timer.note(**extra)


class TurnTimer:
    def __init__(self) -> None:
        self.marks: dict[str, float] = {}
        self.extra: dict[str, int] = {}

    def mark(self, name: str, t: float | None = None) -> None:
        """Record the first occurrence of ``name``; later calls are ignored."""
        self.marks.setdefault(name, time.monotonic() if t is None else t)

    def note(self, **counts: int) -> None:
        """Attach numeric facts, e.g. prompt tokens processed vs. cached."""
        self.extra.update({k: int(v) for k, v in counts.items() if v is not None})

    def stages_ms(self) -> dict[str, int]:
        out = {}
        for name, a, b in STAGES:
            if a in self.marks and b in self.marks:
                out[name] = round((self.marks[b] - self.marks[a]) * 1000)
        if "endpoint_decided" in self.marks and "eos_wait" in out:
            out["endpoint_detect"] = round((self.marks["endpoint_decided"] - self.marks["speech_end"]) * 1000)
            out["capture_close"] = round((self.marks["endpoint"] - self.marks["endpoint_decided"]) * 1000)
        if "speech_end" in self.marks and "audio_start" in self.marks:
            out["total"] = round((self.marks["audio_start"] - self.marks["speech_end"]) * 1000)
            if "dac_start" in self.marks:
                out["total_to_dac"] = round((self.marks["dac_start"] - self.marks["speech_end"]) * 1000)
        if "audio_start" in self.marks and "output_drained" in self.marks:
            out["reply_playback"] = round((self.marks["output_drained"] - self.marks["audio_start"]) * 1000)
        return out

    def summary(self) -> str:
        parts = [f"{k}={v}" for k, v in self.stages_ms().items()]
        parts += [f"{k}={v}" for k, v in self.extra.items()]
        return " ".join(parts)

    def log(self) -> None:
        s = self.summary()
        if s:
            log.info("turn ms: %s", s)
