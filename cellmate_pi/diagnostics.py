"""Numeric counters only. Linux power_supply support is optional."""

import asyncio
import logging
import time
from collections import Counter
from pathlib import Path

metrics = Counter()


def number(path):
    try:
        return int(Path(path).read_text().strip())
    except (ValueError, OSError):
        return -1


def battery(cfg):
    if not cfg.battery_path:
        return None
    root = Path(cfg.battery_path)
    capacity = number(root / "capacity")
    if not 0 <= capacity <= 100:
        return None
    try:
        state = (root / "status").read_text().strip()
    except OSError:
        return None
    if state not in {"Charging", "Full", "Discharging"}:
        return None
    return capacity, state != "Discharging"


class Monitor:
    def __init__(self):
        self.wall = time.monotonic()
        self.cpu = time.process_time()

    def report(self, audio):
        now, cpu = time.monotonic(), time.process_time()
        elapsed = now - self.wall
        percent = round(100 * (cpu - self.cpu) / max(0.001, elapsed), 2)
        self.wall, self.cpu = now, cpu
        stats = dict(
            metrics,
            cpu_pct=percent,
            tasks=len(asyncio.all_tasks()),
            temp_mC=number("/sys/class/thermal/thermal_zone0/temp"),
            mic_depth=audio._mic[1].qsize() if audio._mic else 0,
            playback_depth=len(audio.player._queue),
            underflows=audio.underflows,
            overflows=audio.overflows,
        )
        for path, keys in (("/proc/self/status", {"VmRSS", "VmSwap"}), ("/proc/meminfo", {"MemAvailable"})):
            try:
                for line in Path(path).read_text().splitlines():
                    key, _, value = line.partition(":")
                    if key in keys:
                        stats[key + "_kB"] = int(value.split()[0])
            except (OSError, ValueError):
                pass
        logging.getLogger(__name__).info("phone metrics %s", stats)
        return stats
