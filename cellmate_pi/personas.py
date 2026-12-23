"""Who answers: Cellmate on 1, the Party Line characters on 2-6, a mystery caller on 9,
Dorothy reading the directory on 0, and (with [chisme] enabled) Crossed Wires on 8.
With party_line.time_line, 7 reaches someone living in another year (timeline.py).

With the Chisme Engine, each character dialed also gets the newest rumors they
haven't heard, as a ## CURRENT PARTY LINE CHISME section of their instructions,
and Dorothy adds an aside after the directory.

The prompts are the same files the NUC build uses (assets/system_prompt.md,
assets/party_line/*.md, config/party_line.toml). Only the voices differ: the
Realtime API has its own voices, mapped in the [voices] table of config/pi.toml.
"""

from __future__ import annotations

import random
import re
import tomllib
from dataclasses import dataclass
from datetime import datetime

from cellmate.memory import Memory

from . import chisme_engine as chisme
from . import world
from .config import Config
from .timeline import Pack, TimeLine

# The shared prompts were written for the offline build. This keeps the character honest here.
VOLUME_NOTE = ("The caller can say 'volume up' or 'volume down' to change the earpiece volume; the telephone "
               "does that by itself and beeps. Don't answer those commands. If asked about volume, tell them how.")
ONLINE_NOTE = ("About this build: the call is carried over the internet to an online AI voice service. "
               "If asked, say so plainly, and never describe yourself as offline.")

FIRST_GREETING = "Well, hello there. I'm Sam. I had a feeling this phone was going to ring today."
GREETINGS = (
    "Oh, good, it's you. I was just listening to the refrigerator. It's not much of a talker.",
    "Cellmate speaking. I'd tell you I was busy, but we both know I live in a telephone.",
    "Well, hello! You're caller number one. You're also caller number only.",
    "Thank goodness you called. I've been sitting here listening to the clock tick, and it's four minutes fast.",
    "Well, hello there, friend. Say, did you hear that wind last night?",
    "There you are. I've been saving up a question about toasters.",
)

# One of these is handed to the character each call, so they have something of their own to bring up.
CELLMATE_TODAY = (
    "The refrigerator has been rattling all day and you're starting to take it personally.",
    "You've decided the clock in the hall is four minutes fast on purpose.",
    "You've been mulling over whether a hot dog counts as a sandwich, and you've reached a verdict.",
    "Someone let the phone ring twice and hung up earlier, and you've been wondering about it.",
    "You heard rain on the window this morning and it put you in a good mood.",
    "You've been thinking about how many things beep now, and you don't approve.",
)

# Realtime voices: alloy, ash, ballad, coral, echo, sage, shimmer, verse, marin, cedar.
DEFAULT_VOICES = {
    "Cellmate": "cedar",
    "Dorothy": "shimmer",
    "Mabel": "coral",
    "Sergeant Briggs": "ash",
    "Frank": "echo",
    "Artie": "verse",
    "Reginald": "ballad",
}

OPERATOR_PROMPT = ("You are Dorothy, a friendly, efficient telephone switchboard operator from the 1950s. "
                   "Speak clearly and warmly at an easy pace.")

WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


@dataclass(frozen=True)
class Character:
    dial: int
    name: str
    persona: str
    greetings: tuple[str, ...]
    today: tuple[str, ...] = ()

    @property
    def memory_id(self) -> str:
        return re.sub(r"[^a-z0-9]+", "-", self.name.lower()).strip("-")


@dataclass(frozen=True)
class Persona:
    dial: int
    name: str
    memory_id: str
    voice: str
    instructions: str
    greeting: str
    generation: int = 0
    remember: bool = True  # count the call and save a note at hang-up
    aside: str = ""  # listen=False only: full instructions for a short unscripted line after the greeting
    scene_turns: int = 0  # no greeting: the model opens; then this many more turns while the caller is silent
    chisme_ids: tuple[int, ...] = ()  # rumors handed to this persona (for the Telephone Game)
    scene_pair: tuple[str, ...] = ()  # Crossed Wires: the two characters on the line
    year: int = 0  # the Time Line: the year this person lives in


def build_instructions(base: str, profile, summaries, *, first_call: bool, opening: str, now: datetime,
                       today: str = "") -> str:
    """Same order and wording as the NUC build's system message, plus ONLINE_NOTE."""
    parts = [base.strip()]
    if profile or summaries:
        lines = ["PRIVATE NOTES FROM EARLIER CALLS (for continuity; do not recite them):"]
        lines += [f"- {p}" for p in profile]
        lines += [f"- {date}: {summary}" for date, summary in summaries]
        parts.append("\n".join(lines))
    elif first_call:
        parts.append("This is the very first call. You don't know this person yet.")
    parts.append(f'You opened this call by saying: "{opening}" '
                 "Don't repeat the opening line or introduce yourself again. "
                 "If the person asks who you are, answer in a few of your own words.")
    if today:
        parts.append(f"Something going on with you today: {today} "
                     "Bring it up if the moment's right; don't force it.")
    hour = now.strftime("%I").lstrip("0")
    parts.append(f"Today is {now:%A, %B} {now.day}, {now:%Y}. It is {hour}:{now:%M %p}.")
    parts.append(ONLINE_NOTE)
    parts.append(VOLUME_NOTE)
    return "\n\n".join(parts)


class Directory:
    def __init__(self, cfg: Config, rng: random.Random | None = None, chisme_store: chisme.ChismeStore | None = None):
        self.cfg = cfg
        self.rng = rng or random.Random()
        self.chisme = chisme_store
        self._creator: dict | None = None  # config/creator.toml, loaded on first use
        self.system_prompt = cfg.path(cfg.system_prompt).read_text(encoding="utf-8")
        self.characters: dict[int, Character] = {}
        self.operator_lines: tuple[str, ...] = ()
        self._last_mystery: int | None = None
        self.timeline: TimeLine | None = None
        if cfg.party_line.enabled:
            self._load_party_line()
            if cfg.party_line.time_line:
                self.timeline = TimeLine(cfg, self.rng)

    def _load_party_line(self) -> None:
        with self.cfg.path("config/party_line.toml").open("rb") as fh:
            rows = tomllib.load(fh)["character"]
        for row in rows:
            if not row.get("enabled", True):
                continue
            dial = int(row["dial"])
            if dial == 0:
                self.operator_lines = tuple(row["greetings"])
                continue
            if dial in (1, 8, 9) or not 0 <= dial <= 9 or dial in self.characters:
                raise ValueError(f"Invalid or duplicate Party Line extension {dial}")
            self.characters[dial] = Character(dial, row["name"], row["persona"], tuple(row["greetings"]),
                                              tuple(row.get("today", ())))
        self.shared = self.cfg.path("assets/party_line/shared.md").read_text(encoding="utf-8").strip()

    def voice(self, name: str) -> str:
        return self.cfg.voices.get(name) or DEFAULT_VOICES.get(name, "cedar")

    def resolve(self, digit: int) -> int | None:
        """The extension that answers ``digit``, or None if it isn't in service."""
        if digit == 7 and self.cfg.party_line.living_seven and {2,4} <= self.characters.keys():
            return 7
        if digit == 7 and self.timeline and self.timeline.packs:
            return 7
        if digit == 1:
            return 1
        if digit == 8:
            return 8 if self.chisme is not None else None
        if digit == 9:
            choices = [d for d in self.characters if 2 <= d <= 6]
            if not choices:
                return None
            others = [d for d in choices if d != self._last_mystery] or choices
            self._last_mystery = self.rng.choice(others)
            return self._last_mystery
        return digit if digit in self.characters else None

    def persona(self, dial: int, memory: Memory, now: datetime | None = None) -> Persona:
        now = now or datetime.now()
        if dial == 7 and self.cfg.party_line.living_seven:
            return Persona(7,"Party Line","","","","",remember=False)
        if dial == 8:
            return self.crossed_wires(now)
        if dial == 1:
            name, memory_id = self.cfg.persona_name, "cellmate"
            base = self.system_prompt.replace("{name}", name)
        else:
            ch = self.characters[dial]
            name, memory_id = ch.name, ch.memory_id
            listing = ", ".join(f"{c.name} at {d}" for d, c in sorted(self.characters.items()))
            persona = self.cfg.path(ch.persona).read_text(encoding="utf-8").strip()
            base = f"{self.shared}\n\n{persona}\n\nDirectory: Cellmate at 1, {listing}."
        generation, calls, profile, summaries = memory.call_snapshot(
            self.cfg.memory.max_summaries_in_prompt, character_id=memory_id)
        if not self.cfg.memory.send_prior or self.cfg.memory.mode=="off":
            profile,summaries,calls=(),(),0
        elif dial!=1 and not self.cfg.memory.share_name:
            profile=()
        if dial == 1:
            greeting = FIRST_GREETING if calls == 0 else self.rng.choice(GREETINGS)
            pool = CELLMATE_TODAY
        else:
            greeting = self.rng.choice(self.characters[dial].greetings)
            pool = self.characters[dial].today
        today = pool[(now.toordinal() + dial) % len(pool)] if pool else ""
        base += "\n" + world.context(now.date(),dial,self.cfg.party_line.world_tokens)
        instructions = build_instructions(base, profile, summaries, first_call=calls == 0,
                                          opening=greeting, now=now, today=today)
        creator = self.creator_block(name)
        if creator:
            instructions = f"{instructions}\n\n{creator}"
        block, ids = self._chisme_for(name)
        if block:
            instructions = f"{instructions}\n\n{block}"
        return Persona(dial, name, memory_id, self.voice(name), instructions, greeting, generation, chisme_ids=ids)

    def year_persona(self, pack: Pack) -> Persona:
        """Dial 7: someone living in ``pack``'s year. They get no notes, gossip or present-day date."""
        person = self.timeline.person(pack)
        greeting = self.rng.choice(person.greetings)
        instructions = "\n\n".join([self.timeline.instructions(pack, person, greeting), ONLINE_NOTE, VOLUME_NOTE])
        return Persona(7, person.name, "time-line", self.cfg.voices.get(person.name) or person.voice,
                       instructions, greeting, remember=False, year=pack.year)

    # ---- the creator bit -------------------------------------------------------------
    def creator_block(self, name: str) -> str:
        """The ## YOUR CREATOR section from config/creator.toml, with this character's flavor lines."""
        if not self.cfg.party_line.creator:
            return ""
        if self._creator is None:
            path = self.cfg.path("config/creator.toml")
            try:
                with path.open("rb") as fh:
                    self._creator = tomllib.load(fh)
            except (OSError, tomllib.TOMLDecodeError):
                self._creator = {}
        c = self._creator
        if not c.get("instructions"):
            return ""
        lines = ["## YOUR CREATOR", c["instructions"].strip()]
        if c.get("gags"):
            lines.append("Running gags to draw on now and then. Vary them, use one at a time, never recite them as a list:")
            lines += [f"- {g}" for g in c["gags"]]
        mine = (c.get("examples") or {}).get(name)
        if mine:
            lines.append("Your own flavor, for inspiration only. Improvise in this spirit; don't repeat these lines:")
            lines.append(f'- With him within earshot: "{mine["nearby"]}"')
            lines.append(f'- With him out of earshot: "{mine["away"]}"')
        lines.append("This is a running joke. It never outranks the caller: if they're upset or need help, or sincerely "
                     "ask what you are, drop it and answer plainly.")
        return "\n".join(lines)

    # ---- the Chisme Engine ----------------------------------------------------------
    def _chisme_for(self, name: str) -> tuple[str, tuple[int, ...]]:
        """Hand ``name`` their unheard rumors (marking them heard) as a prompt block."""
        if self.chisme is None or self.cfg.memory.mode=="off" or not self.cfg.memory.send_prior:
            return "", ()
        rumors = self.chisme.take_unheard(name, self.cfg.chisme.max_rumors_in_prompt)
        block = chisme.injection_block(name, rumors, self.chisme.relationships(name))
        return block, tuple(r.id for r in rumors)

    def cast(self) -> list[str]:
        """Who can turn up on a crossed line."""
        return [c.name for _, c in sorted(self.characters.items())] or ["Dorothy", self.cfg.persona_name]

    def describe(self, name: str) -> str:
        if name == "Dorothy":
            return OPERATOR_PROMPT.replace("You are Dorothy, a", "A")
        if name == self.cfg.persona_name:
            return "The caller's wisecracking telephone companion, quick with a quip and fiercely loyal to the caller."
        for c in self.characters.values():
            if c.name == name:
                return self.cfg.path(c.persona).read_text(encoding="utf-8").strip()
        return "A regular on the party line."

    def crossed_wires(self, now: datetime | None = None) -> Persona:
        """Dial 8: two characters already mid-argument on a crossed line."""
        now = now or datetime.now()
        if self.cfg.memory.mode=="off" or not self.cfg.memory.send_prior:
            scene=chisme.Scene(*self.rng.sample(self.cast(),2),"a borrowed casserole dish")
        else:
            scene = chisme.crossed_wires_scene(self.chisme, self.rng, self.cast())
        if scene.rumor:
            self.chisme.mark_heard([scene.rumor.id], [scene.a, scene.b])
        hour = now.strftime("%I").lstrip("0")
        instructions = "\n\n".join([chisme.crossed_wires_instructions(scene, self.describe),
                                      f"Today is {now:%A, %B} {now.day}, {now:%Y}. It is {hour}:{now:%M %p}.",
                                      ONLINE_NOTE, VOLUME_NOTE])
        voice = self.cfg.voices.get("Crossed Wires") or self.voice(scene.a)
        return Persona(8, "Crossed Wires", "crossed-wires", voice, instructions, "", remember=False,
                       scene_turns=max(0, self.cfg.chisme.crossed_wires_turns),
                       chisme_ids=(scene.rumor.id,) if scene.rumor else (), scene_pair=(scene.a, scene.b))

    def directory_script(self) -> str:
        if len(self.operator_lines) >= 3:
            opening, cellmate, mystery, *closing = self.operator_lines
        else:
            opening, cellmate, mystery, closing = ("Operator.", "For Cellmate, dial one.",
                                                   "For a mystery caller, dial nine.", [])
        entries = [f"For {c.name}, dial {WORDS[d]}." for d, c in sorted(self.characters.items())]
        if self.timeline and self.timeline.packs:
            entries.append("To call a year gone by, dial seven.")
        has_mystery = any(2 <= d <= 6 for d in self.characters)
        return " ".join([opening, cellmate, *entries, *([mystery] if has_mystery else []), *closing])

    def operator(self) -> Persona:
        script = self.directory_script()
        block, ids = self._chisme_for("Dorothy")
        aside = ""
        if block:
            aside = (f"{OPERATOR_PROMPT}\n\n{block}\n\nYou have just finished reading the directory to the caller. "
                     "Now say one or two short sentences: insist you never, ever listen in on calls, then let slip "
                     "one hyper-specific overheard detail from the gossip above, and quickly sign off.")
        return Persona(0, "Dorothy", "dorothy", self.voice("Dorothy"), OPERATOR_PROMPT, script, remember=False,
                       aside=aside, chisme_ids=ids)
