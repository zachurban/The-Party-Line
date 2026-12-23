"""Local directory and Piper voices for the rotary party line."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass

from .config import Config
from .tts import PiperTTS, warm_up


@dataclass(frozen=True)
class Character:
    dial: int
    name: str
    enabled: bool
    voice: str
    length_scale: float
    persona: str
    greetings: tuple[str, ...]
    today: tuple[str, ...] = ()  # used by the Pi build; one is picked per call

    @property
    def memory_id(self) -> str:
        return re.sub(r"[^a-z0-9]+", "-", self.name.lower()).strip("-")


def load_characters(cfg: Config) -> dict[int, Character]:
    with cfg.path("config/party_line.toml").open("rb") as fh:
        rows = tomllib.load(fh)["character"]
    directory = {}
    ids = {"cellmate"}
    for row in rows:
        character = Character(**{**row, "greetings": tuple(row["greetings"]),
                                   "today": tuple(row.get("today", ()))})
        if not character.enabled:
            continue
        if character.dial in (1, 8, 9) or not 0 <= character.dial <= 9 or character.dial in directory:
            raise ValueError(f"Invalid or duplicate Party Line extension {character.dial}")
        if not character.memory_id or character.memory_id in ids:
            raise ValueError(f"Invalid or duplicate Party Line name {character.name!r}")
        if not 3 <= len(character.greetings) <= 5 or not 0 < character.length_scale < float("inf"):
            raise ValueError(f"Invalid greetings or length scale for {character.name}")
        ids.add(character.memory_id)
        directory[character.dial] = character
    if 0 not in directory:
        raise ValueError("Party Line needs an enabled operator on extension 0")
    return directory


class PartyLine:
    def __init__(self, cfg: Config):
        self.outside_enabled = cfg.OUTSIDE_LINE_ENABLED
        self.directory = load_characters(cfg)
        self.prompts = {}
        self.voices = {}
        shared = cfg.path("assets/party_line/shared.md").read_text(encoding="utf-8").strip()
        directory = ", ".join(f"{character.name} at {digit}" for digit, character in sorted(self.directory.items())
                              if digit)
        for digit, character in self.directory.items():
            if digit:
                persona = cfg.path(character.persona).read_text(encoding="utf-8").strip()
                self.prompts[digit] = f"{shared}\n\n{persona}\n\nDirectory: Cellmate at 1, {directory}."
            voice = PiperTTS(str(cfg.path(character.voice)), character.length_scale)
            warm_up(voice)
            self.voices[digit] = voice

    def directory_script(self) -> str:
        words = "zero one two three four five six seven eight nine".split()
        entries = [
            f"For {entry.name}, dial {words[digit]}."
            for digit, entry in sorted(self.directory.items()) if digit
        ]
        if self.outside_enabled:
            entries.append("For an outside line, dial eight.")
        opening, cellmate, mystery, *closing = self.directory[0].greetings
        has_mystery = any(2 <= digit <= 6 for digit in self.directory)
        return " ".join([opening, cellmate, *entries, *([mystery] if has_mystery else []), *closing])
