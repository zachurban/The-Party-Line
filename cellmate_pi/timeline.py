"""The Time Line: dial 7, then a year, and talk to someone living in it.

Each year is a pack in assets/timeline/<year>.toml: a date and place, checked facts,
one or more invented people, and which old broadcast to play first. Packs are written
and reviewed ahead of time; nothing is looked up during a call. The broadcast is
optional and lives in var/timeline/<year>.wav (scripts/fetch_broadcasts.py puts it there).

Nothing about these calls is remembered: no notes, no gossip.
"""

from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from .announcements import read

log = logging.getLogger(__name__)
PACKS = "assets/timeline"
FIRST_YEAR = 1876  # the telephone's patent
FADE_S = 6.0  # the end of the broadcast plays quietly under the greeting
MAX_BROADCAST_S = 60


@dataclass(frozen=True)
class Person:
    name: str
    persona: str
    greetings: tuple[str, ...]
    voice: str = "cedar"


@dataclass(frozen=True)
class Pack:
    year: int
    when: str
    where: str
    facts: tuple[str, ...]
    people: tuple[Person, ...]
    connect_line: str = ""
    after_line: str = ""
    broadcast: dict | None = None


def load_pack(path: Path) -> Pack:
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    people = tuple(Person(p["name"], p["persona"].strip(), tuple(p["greetings"]), p.get("voice", "cedar"))
                   for p in raw["person"])
    pack = Pack(int(raw["year"]), raw["when"], raw["where"], tuple(raw["facts"]), people,
                raw.get("connect_line", ""), raw.get("after_line", ""), raw.get("broadcast"))
    if path.stem != str(pack.year) or not people or not all(p.greetings for p in people):
        raise ValueError(f"{path.name}: the file name must match the year, and every person needs a greeting")
    return pack


def load_packs(root: Path) -> dict[int, Pack]:
    """Every usable pack. A broken one is reported and left out, so the phone still starts."""
    packs = {}
    for path in sorted(root.glob("*.toml")):
        try:
            pack = load_pack(path)
        except (OSError, KeyError, TypeError, ValueError) as e:  # TOMLDecodeError is a ValueError
            log.warning("ignoring year pack %s: %s: %s", path.name, type(e).__name__, e)
            continue
        packs[pack.year] = pack
    return packs


class TimeLine:
    def __init__(self, cfg, rng):
        self.cfg, self.rng = cfg, rng
        self.packs = load_packs(cfg.path(PACKS))
        self.shared = cfg.path(PACKS + "/shared.md").read_text(encoding="utf-8").strip()
        self._next: dict[int, int] = {}  # whose turn it is to answer, per year

    @staticmethod
    def valid(year: int, today: date | None = None) -> bool:
        return FIRST_YEAR <= year <= (today or date.today()).year

    def nearest(self, year: int) -> Pack:
        return self.packs[min(self.packs, key=lambda y: (abs(y - year), y))]

    def person(self, pack: Pack) -> Person:
        n = self._next.get(pack.year, self.rng.randrange(len(pack.people)))
        self._next[pack.year] = (n + 1) % len(pack.people)
        return pack.people[n]

    def instructions(self, pack: Pack, person: Person, opening: str) -> str:
        facts = "\n".join(f"- {f}" for f in pack.facts)
        return "\n\n".join([
            self.shared,
            f"WHO YOU ARE\n{person.persona}",
            (f"RIGHT NOW\nIt is {pack.when}. You're at home in {pack.where}, by the radio. "
             "It stays that moment for the whole call."),
            f"FACTS\n{facts}",
            f'You answered this call by saying: "{opening}" Don\'t say it again.',
        ])

    def broadcast(self, pack: Pack, rate: int) -> tuple[np.ndarray, Bed] | None:
        """The clip in the clear, and its tail to fade under the greeting. None if it isn't on this phone."""
        path = self.cfg.path(self.cfg.memory.data_dir) / "timeline" / f"{pack.year}.wav"
        if not path.exists():
            return None
        try:
            x = read(path, rate, MAX_BROADCAST_S)
        except (OSError, EOFError, ValueError) as e:
            log.warning("can't play the %d broadcast (%s)", pack.year, type(e).__name__)
            return None
        split = max(0, len(x) - int(rate * FADE_S))
        clear, tail = x[:split].copy(), x[split:]
        n = min(len(clear), rate)
        clear[len(clear) - n:] *= np.linspace(1.0, Bed.LEVEL, n, dtype=np.float32)
        return clear, Bed(tail)


class Bed:
    """The radio being turned down: mixed under the call (Player.room), so it never counts as speech."""

    LEVEL = 0.4

    def __init__(self, samples: np.ndarray):
        self.samples = samples * np.linspace(self.LEVEL, 0.0, len(samples), dtype=np.float32)
        self.offset = 0

    def mix(self, out: np.ndarray) -> None:
        part = self.samples[self.offset:self.offset + len(out)]
        out[:len(part)] += part
        np.clip(out, -1, 1, out=out)
        self.offset += len(part)


def tuning(rate: int, level: float, seconds: float = 1.6) -> np.ndarray:
    """Relay clicks, then static with a whistle sliding through it, like a dial being tuned."""
    rng = np.random.default_rng()
    t = np.arange(int(rate * seconds)) / rate
    hiss = np.convolve(rng.normal(size=len(t)), np.ones(8) / 8, "same") * np.sin(np.pi * t / seconds) ** 0.5
    pitch = 300 + 1500 * np.abs(t / seconds - 0.6)
    whistle = np.sin(2 * np.pi * np.cumsum(pitch) / rate) * np.sin(np.pi * t / seconds) ** 2
    y = level * (1.2 * hiss + 0.25 * whistle)
    clicks = np.zeros(int(rate * 0.6))
    n = int(rate * 0.012)
    burst = rng.normal(size=n) * np.exp(-np.linspace(0, 6, n))
    for at in (0.05, 0.17, 0.29, 0.45):
        i = int(rate * at)
        clicks[i:i + n] += level * 1.5 * burst
    return np.clip(np.concatenate([clicks, y]), -1, 1).astype(np.float32)
