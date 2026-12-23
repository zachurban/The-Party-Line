"""The Chisme Engine: telenovela-style gossip that travels around the Party Line.

    chisme.db (in the memory directory, next to the caller memory)
        rumors         id, source_character, raw_fact, novella_spin, implicated_char,
                       drama_level (1-10), heard_by (JSON list of names), is_offscreen, created_at
        relationships  char_a, char_b, status, reason, updated_at

After a call, ``extract_chisme`` twists one mundane detail from it into 1960s
telenovela gossip (or mutates a rumor that came up, Telephone-Game style).
When a character is dialed, ``take_unheard`` hands them the newest rumors they
haven't heard and ``injection_block`` turns those into a prompt section.
``run_daily`` (see daily_chisme.py) adds one off-screen development a day.

Privacy, like cellmate.memory: the free-text columns (raw_fact, novella_spin,
reason) are Fernet-encrypted with chisme.key (mode 0600). ``wipe`` shreds the
key and deletes the database. Words are never logged.

Everything here is blocking (sqlite3, urllib). The phone calls it from a
worker thread so a hang-up never waits on it.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import random
import sqlite3
import threading
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

from cellmate.safety import Level, output_is_unsafe, screen

log = logging.getLogger(__name__)

DB_FILE = "chisme.db"
KEY_FILE = "chisme.key"
STATUSES = ("feuding", "secret_alliance", "suspicious", "icy")
MAX_FACT, MAX_SPIN, MAX_REASON = 240, 500, 240
MAX_TRANSCRIPT_CHARS = 6000

LENSES = {
    "Dorothy": "Switchboard gatekeeper. You insist you never, ever listen in on calls, then drop a "
               "hyper-specific overheard detail anyway.",
    "Cellmate": "Chaotic confidant. You take the caller's side every time and egg them on to confront "
                "the Party Line folks about it, all in fun.",
    "Mabel": "Weaponized sweetheart. You deliver lethal gossip wrapped in fake concern: "
             "'I'm only saying this because I care, honey.'",
    "Sergeant Briggs": "Paranoid interrogator. You treat petty drama like a security breach that needs a full "
                       "debrief.",
    "Frank": "Grumpy realist. You pretend you couldn't care less, while somehow knowing every single detail.",
    "Artie": "Conspiracy theorist. You tie mundane comments into elaborate fabricated plots.",
    "Reginald": "Pearl-clutcher. You are positively horrified by the lack of decorum.",
}
ALIASES = {"sgt. briggs": "Sergeant Briggs", "sgt briggs": "Sergeant Briggs", "briggs": "Sergeant Briggs",
           "the sergeant": "Sergeant Briggs", "the operator": "Dorothy"}

Llm = Callable[[list[dict]], dict]


class ChismeError(Exception):
    pass


@dataclass
class Rumor:
    id: int
    source_character: str
    raw_fact: str
    novella_spin: str
    implicated_char: str | None
    drama_level: int
    heard_by: list[str]
    is_offscreen: bool
    created_at: str


@dataclass
class Relationship:
    char_a: str
    char_b: str
    status: str
    reason: str
    updated_at: str


def party_line_names(cfg) -> list[str]:
    """Dorothy, Cellmate and the enabled Party Line characters, by name."""
    names = ["Dorothy", cfg.persona_name]
    path = cfg.path("config/party_line.toml")
    if cfg.party_line.enabled and path.exists():
        with path.open("rb") as fh:
            rows = tomllib.load(fh).get("character", [])
        names += [r["name"] for r in rows if r.get("enabled", True) and 2 <= int(r["dial"]) <= 6]
    return names


# ---- the gpt-4o-mini call ---------------------------------------------------------
def chat_json(messages: list[dict], *, model: str, api_key: str, url: str, timeout: float) -> dict:
    """One Chat Completions request in JSON mode, with the standard library only."""
    if not api_key:
        raise ChismeError("no API key")
    body = json.dumps({"model": model, "messages": messages, "temperature": 1.0,
                       "response_format": {"type": "json_object"}}).encode()
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
        return json.loads(data["choices"][0]["message"]["content"])
    except urllib.error.HTTPError as e:
        raise ChismeError(f"HTTP {e.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ChismeError(type(e).__name__) from None
    except (KeyError, IndexError, ValueError) as e:
        raise ChismeError(f"unexpected reply ({type(e).__name__})") from None


def openai_llm(cfg) -> Llm:
    c = cfg.chisme
    return lambda messages: chat_json(messages, model=c.model, api_key=cfg.api_key, url=c.url, timeout=c.timeout_s)


# ---- the store ----------------------------------------------------------------------
class ChismeStore:
    def __init__(self, data_dir: Path, characters: Iterable[str]):
        self.dir = Path(data_dir)
        self.path = self.dir / DB_FILE
        self.characters = list(dict.fromkeys(characters))
        self.epoch_path = self.dir / "chisme.epoch"
        self._lock = threading.RLock()

    @property
    def generation(self) -> int:
        try:
            return int(self.epoch_path.read_text())
        except FileNotFoundError:
            return 0

    @contextmanager
    def _exclusive(self):
        # The timer runs in another process. Never hold this lock during HTTP.
        with self._lock:
            self.dir.mkdir(mode=0o700,parents=True,exist_ok=True)
            with (self.dir / "chisme.lock").open("ab") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                yield

    # -- plumbing
    def _fernet(self) -> Fernet:
        self.dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.dir, 0o700)
        key_path = self.dir / KEY_FILE
        if not key_path.exists():
            fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(Fernet.generate_key())
                fh.flush()
                os.fsync(fh.fileno())
        return Fernet(key_path.read_bytes().strip())

    def _db(self) -> sqlite3.Connection:
        self.dir.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE IF NOT EXISTS rumors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_character TEXT NOT NULL,
                raw_fact TEXT NOT NULL,
                novella_spin TEXT NOT NULL,
                implicated_char TEXT,
                drama_level INTEGER NOT NULL CHECK (drama_level BETWEEN 1 AND 10),
                heard_by TEXT NOT NULL DEFAULT '[]',
                is_offscreen INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS relationships (
                char_a TEXT NOT NULL,
                char_b TEXT NOT NULL,
                status TEXT NOT NULL,
                reason TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (char_a, char_b));
        """)
        os.chmod(self.path, 0o600)
        return db

    def _enc(self, f: Fernet, text: str) -> str:
        return f.encrypt(text.encode()).decode()

    @staticmethod
    def _dec(f: Fernet, token: str) -> str | None:
        try:
            return f.decrypt(token.encode()).decode()
        except (InvalidToken, ValueError):
            return None  # written under an older key (before a wipe): unreadable by design

    def _rumor(self, f: Fernet, row) -> Rumor | None:
        fact, spin = self._dec(f, row["raw_fact"]), self._dec(f, row["novella_spin"])
        if spin is None:
            return None
        return Rumor(row["id"], row["source_character"], fact or "", spin, row["implicated_char"],
                     row["drama_level"], json.loads(row["heard_by"]), bool(row["is_offscreen"]), row["created_at"])

    def canonical(self, name) -> str | None:
        if not isinstance(name, str) or not name.strip():
            return None
        key = name.strip().lower()
        for c in self.characters:
            if c.lower() == key:
                return c
        alias = ALIASES.get(key)
        return alias if alias in self.characters else None

    # -- rumors
    def add_rumor(self, source: str, raw_fact: str, spin: str, implicated: str | None, drama: int, *,
                  heard_by: Iterable[str] = (), offscreen: bool = False, generation: int | None = None) -> int | None:
        with self._exclusive():
            if generation is not None and generation != self.generation:
                return None
            f = self._fernet()
            with closing(self._db()) as db, db:
                cur = db.execute(
                    "INSERT INTO rumors (source_character, raw_fact, novella_spin, implicated_char, drama_level,"
                    " heard_by, is_offscreen, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (source, self._enc(f, raw_fact), self._enc(f, spin), implicated, drama,
                     json.dumps(sorted(set(heard_by))), int(offscreen), _now()))
                return cur.lastrowid

    def recent_rumors(self, n: int) -> list[Rumor]:
        with self._exclusive():
            if not self.path.exists():
                return []
            f = self._fernet()
            with closing(self._db()) as db:
                rows = db.execute("SELECT * FROM rumors ORDER BY id DESC LIMIT ?", (max(n, 0) * 3,)).fetchall()
            return [r for r in (self._rumor(f, row) for row in rows) if r][:n]

    def get(self, ids: Iterable[int]) -> list[Rumor]:
        ids = list(ids)
        if not ids or not self.path.exists():
            return []
        with self._exclusive():
            f = self._fernet()
            with closing(self._db()) as db:
                rows = db.execute(f"SELECT * FROM rumors WHERE id IN ({','.join('?' * len(ids))})", ids).fetchall()
            return [r for r in (self._rumor(f, row) for row in rows) if r]

    def mark_heard(self, ids: Iterable[int], names: Iterable[str]) -> None:
        names = [n for n in names if n]
        with self._lock:
            if not self.path.exists():
                return
            with closing(self._db()) as db, db:
                for rid in ids:
                    row = db.execute("SELECT heard_by FROM rumors WHERE id = ?", (rid,)).fetchone()
                    if row:
                        heard = sorted(set(json.loads(row["heard_by"])) | set(names))
                        db.execute("UPDATE rumors SET heard_by = ? WHERE id = ?", (json.dumps(heard), rid))

    def take_unheard(self, character: str, n: int) -> list[Rumor]:
        """The newest ``n`` rumors ``character`` hasn't heard, now marked as heard."""
        with self._lock:
            if n <= 0 or not self.path.exists():
                return []
            f = self._fernet()
            with closing(self._db()) as db:
                rows = db.execute("SELECT * FROM rumors ORDER BY id DESC LIMIT 60").fetchall()
            picked = []
            for row in rows:
                if character in json.loads(row["heard_by"]):
                    continue
                rumor = self._rumor(f, row)
                if rumor:
                    picked.append(rumor)
                if len(picked) == n:
                    break
            self.mark_heard([r.id for r in picked], [character])
            return picked

    def hottest(self, window: int = 20) -> Rumor | None:
        """The most dramatic of the recent rumors, preferring one that implicates someone."""
        recent = self.recent_rumors(window)
        if not recent:
            return None
        return max(recent, key=lambda r: (r.implicated_char is not None and r.implicated_char != r.source_character,
                                          r.drama_level, r.id))

    # -- relationships
    def set_relationship(self, a: str, b: str, status: str, reason: str, *, generation: int | None = None) -> bool:
        a, b = sorted((a, b))
        with self._exclusive():
            if generation is not None and generation != self.generation:
                return False
            f = self._fernet()
            with closing(self._db()) as db, db:
                db.execute("INSERT OR REPLACE INTO relationships VALUES (?, ?, ?, ?, ?)",
                           (a, b, status, self._enc(f, reason), _now()))
            return True

    def relationships(self, character: str | None = None) -> list[Relationship]:
        with self._exclusive():
            if not self.path.exists():
                return []
            f = self._fernet()
            with closing(self._db()) as db:
                rows = db.execute("SELECT * FROM relationships ORDER BY updated_at DESC").fetchall()
            out = []
            for row in rows:
                if character and character not in (row["char_a"], row["char_b"]):
                    continue
                out.append(Relationship(row["char_a"], row["char_b"], row["status"],
                                        self._dec(f, row["reason"]) or "", row["updated_at"]))
            return out

    # -- erase all memory
    def wipe(self) -> None:
        """Shred the key, delete the database. Matches cellmate.memory.Memory.wipe."""
        with self._exclusive():
            tmp=self.epoch_path.with_suffix(".tmp")
            tmp.write_text(str(self.generation+1))
            tmp.replace(self.epoch_path)
            key_path = self.dir / KEY_FILE
            if key_path.exists():
                size = max(key_path.stat().st_size, 64)
                with key_path.open("r+b") as fh:
                    fh.write(os.urandom(size))
                    fh.flush()
                    os.fsync(fh.fileno())
                key_path.unlink()
            for suffix in ("", "-journal", "-wal", "-shm"):
                Path(f"{self.path}{suffix}").unlink(missing_ok=True)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---- prompts --------------------------------------------------------------------------
def _safe(text: str) -> bool:
    return bool(text) and not output_is_unsafe(text) and screen(text).level < Level.CRISIS


def injection_block(character: str, rumors: list[Rumor], relationships: list[Relationship]) -> str:
    """The ## CURRENT PARTY LINE CHISME section for ``character``'s instructions ('' if nothing to say)."""
    if not rumors and not relationships:
        return ""
    lines = ["## CURRENT PARTY LINE CHISME",
             f"Your gossip style: {LENSES.get(character, 'You love a good piece of gossip.')}"]
    if rumors:
        lines.append("Fresh gossip that just came over the party line (exaggerated, half-true telenovela "
                     "rumors about the Party Line folks):")
        for r in rumors:
            who = f"; it drags in {r.implicated_char}" if r.implicated_char else ""
            lines.append(f"- {r.novella_spin} (drama {r.drama_level} out of 10, started with {r.source_character}{who})")
    if relationships:
        lines.append("Who's on the outs with whom:")
        lines += [f"- {r.char_a} and {r.char_b}: {r.status.replace('_', ' ')}{f' ({r.reason})' if r.reason else ''}"
                  for r in relationships[:3]]
    lines.append(
        "How to use it: work at most one piece in naturally when the moment suits, in your own voice; don't recite "
        "it or force it. This is an exception to the rule about not knowing what the caller told others: you may "
        "gossip about these rumors only, never about anything else the caller said elsewhere. It's playful fiction "
        "about the Party Line characters. Never let it outrank the caller: if they're hurting or need help, drop "
        "the gossip entirely. Never encourage real-world confrontations or spreading rumors about real people.")
    return "\n".join(lines)


def _transcript_text(transcript: list[tuple[str, str]]) -> str:
    text = "\n".join(f"{who}: {words}" for who, words in transcript if words and words.strip())
    return text[-MAX_TRANSCRIPT_CHARS:]


EXTRACT_RULES = """\
You are the gossip engine of a 1960s small-town telephone party line. The characters are: {names}.
"The caller" (in the transcript) is the person using the telephone. In the gossip, never call them "the
caller" and never name or describe them: refer to them only as "a certain someone", the way a town gossip
would ("a certain someone burned the toast TWICE!").
Pick ONE mundane, harmless detail and twist it into exaggerated, petty 1960s telenovela gossip: gasps,
scandalized whispers, wild leaps. You may drag in one other character. Never use anything about health,
money troubles, romance or family conflict of real people, crime, self-harm, or anyone's private details.
If nothing mundane and harmless is available, return {{"raw_fact": "", "novella_spin": ""}}.
Reply with JSON only:
{{"raw_fact": "<the plain mundane detail, under 30 words>",
  "novella_spin": "<the gossip as one or two juicy spoken sentences, under 60 words>",
  "implicated_char": "<one character name, or null>",
  "drama_level": <1-10>,
  "mutated_from": <id of the earlier rumor you mutated, or null>,
  "relationship": null or {{"char_a": "<name>", "char_b": "<name>", "status": "{statuses}", "reason": "<short>"}}}}"""


def extract_chisme(store: ChismeStore, transcript: list[tuple[str, str]], *, source_character: str, llm: Llm,
                   discussed: Iterable[Rumor] = (), crossed: tuple[str, str] | None = None,
                   generation: int | None = None) -> Rumor | None:
    """Twist one detail from a finished call into a new rumor (or mutate one that came up) and store it."""
    text = _transcript_text(transcript)
    if not text:
        return None
    generation = store.generation if generation is None else generation
    discussed = list(discussed)
    system = EXTRACT_RULES.format(names=", ".join(store.characters), statuses="|".join(STATUSES))
    parts = []
    if crossed:
        a, b = crossed
        parts.append(f"This call was CROSSED WIRES: the caller was secretly eavesdropping on {a} and {b} "
                     "arguing over a crossed party line. Make the eavesdropping incident itself the rumor "
                     "(a certain someone was listening in on the line!), in the voice of the town gossip. "
                     f"Set implicated_char to {b} or {a}.")
    else:
        parts.append(f"This was a call between the caller and {source_character}.")
    if discussed:
        parts.append("Earlier rumors that were on this character's mind during the call. If the call touched on "
                     "one, mutate it Telephone-Game style into a more dramatic version and set mutated_from:")
        parts += [f"- id {r.id}: {r.novella_spin}" for r in discussed]
    parts.append("Transcript:\n" + text)
    data = llm([{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(parts)}])
    if not isinstance(data, dict):
        raise ChismeError("reply was not a JSON object")
    spin = str(data.get("novella_spin") or "").strip()[:MAX_SPIN]
    fact = str(data.get("raw_fact") or "").strip()[:MAX_FACT]
    if not spin or not _safe(spin) or (fact and not _safe(fact)):
        return None
    source = crossed[0] if crossed else (store.canonical(source_character) or source_character)
    implicated = store.canonical(data.get("implicated_char"))
    if implicated == source:
        implicated = None
    drama = _clamp(data.get("drama_level"))
    parent = next((r for r in discussed if r.id == data.get("mutated_from")), None)
    if parent:
        drama = min(10, max(drama, parent.drama_level + 1))  # the Telephone Game only ever escalates
    heard = [source, *(crossed or ())]
    rid = store.add_rumor(source, fact, spin, implicated, drama, heard_by=heard, generation=generation)
    if rid is None:
        return None
    _apply_relationship(store, data.get("relationship"), generation)
    return Rumor(rid, source, fact, spin, implicated, drama, sorted(set(heard)), False, _now())


DAILY_RULES = """\
You write the off-screen storyline of a 1960s small-town telephone party line, telenovela style.
The characters are: {names}. Invent ONE fresh off-screen development between exactly two of them:
a feud, a secret alliance, or a petty scandal (a borrowed casserole dish, a suspicious hat, a snub at
the church bake sale). Build on the recent rumors and relationships if you can. Keep it petty, funny and
harmless; nothing about health, money troubles, crime or self-harm; never involve the caller.
Reply with JSON only:
{{"source_character": "<name>", "implicated_char": "<a different name>",
  "raw_fact": "<what plainly happened, under 30 words>",
  "novella_spin": "<the gossip as one or two juicy spoken sentences, under 60 words>",
  "drama_level": <1-10>,
  "relationship": {{"char_a": "<name>", "char_b": "<name>", "status": "{statuses}", "reason": "<short>"}}}}"""


def run_daily(store: ChismeStore, *, llm: Llm) -> Rumor:
    """One off-screen development: a new rumor (is_offscreen=1) and an updated relationship."""
    generation = store.generation
    recent = store.recent_rumors(3)
    rels = store.relationships()
    context = ["Recent rumors:", *([f"- {r.novella_spin}" for r in recent] or ["- (none yet)"]),
               "Current relationships:",
               *([f"- {r.char_a} and {r.char_b}: {r.status} ({r.reason})" for r in rels] or ["- (none yet)"])]
    data = llm([{"role": "system", "content": DAILY_RULES.format(names=", ".join(store.characters),
                                                                  statuses="|".join(STATUSES))},
                {"role": "user", "content": "\n".join(context)}])
    if not isinstance(data, dict):
        raise ChismeError("reply was not a JSON object")
    a, b = store.canonical(data.get("source_character")), store.canonical(data.get("implicated_char"))
    spin = str(data.get("novella_spin") or "").strip()[:MAX_SPIN]
    fact = str(data.get("raw_fact") or "").strip()[:MAX_FACT]
    if not a or not b or a == b:
        raise ChismeError("the development didn't name two different characters")
    if not _safe(spin) or (fact and not _safe(fact)):
        raise ChismeError("the development didn't pass the safety screen")
    drama = _clamp(data.get("drama_level"))
    rid = store.add_rumor(a, fact, spin, b, drama, heard_by=[a, b], offscreen=True, generation=generation)
    if rid is None:
        raise ChismeError("memory was erased meanwhile")
    rel = data.get("relationship") or {}
    if not _apply_relationship(store, rel, generation):
        store.set_relationship(a, b, "suspicious", fact[:MAX_REASON], generation=generation)
    return Rumor(rid, a, fact, spin, b, drama, sorted({a, b}), True, _now())


def _apply_relationship(store: ChismeStore, rel, generation: int) -> bool:
    if not isinstance(rel, dict):
        return False
    a, b = store.canonical(rel.get("char_a")), store.canonical(rel.get("char_b"))
    status = str(rel.get("status") or "").strip().lower().replace(" ", "_")
    reason = str(rel.get("reason") or "").strip()[:MAX_REASON]
    if not a or not b or a == b or status not in STATUSES or (reason and not _safe(reason)):
        return False
    return store.set_relationship(a, b, status, reason, generation=generation)


def _clamp(value) -> int:
    try:
        return min(10, max(1, int(value)))
    except (TypeError, ValueError):
        return 5


# ---- dial 8: Crossed Wires --------------------------------------------------------
@dataclass
class Scene:
    a: str
    b: str
    topic: str
    rumor: Rumor | None = None


def crossed_wires_scene(store: ChismeStore, rng: random.Random, cast: list[str]) -> Scene:
    """Who's arguing on the crossed line, and about what.

    The hottest recent rumor that implicates someone; otherwise an active feud; otherwise
    two characters from ``cast`` and a petty quarrel of the model's own invention.
    """
    rumor = store.hottest()
    if rumor and rumor.implicated_char and rumor.implicated_char != rumor.source_character:
        return Scene(rumor.source_character, rumor.implicated_char, rumor.novella_spin, rumor)
    rels = store.relationships()
    feud = next((r for r in rels if r.status == "feuding"), None) or (rels[0] if rels else None)
    if feud:
        topic = f"their {feud.status.replace('_', ' ')} over {feud.reason}" if feud.reason else feud.status
        if rumor:
            topic += f"; and the latest talk of the town: {rumor.novella_spin}"
        return Scene(feud.char_a, feud.char_b, topic, rumor)
    a, b = rng.sample(cast, 2)
    topic = rumor.novella_spin if rumor else "a petty quarrel you invent (a borrowed casserole dish, a snub, a hat)"
    return Scene(a, b, topic, rumor)


def crossed_wires_instructions(scene: Scene, describe: Callable[[str], str]) -> str:
    return "\n\n".join([
        (f'This is "Crossed Wires" on a 1960s small-town party line. You voice TWO people at once, {scene.a} and '
         f"{scene.b}, in a live telephone conversation that is already in progress. They have no idea anyone "
         "else is on the line."),
        f"{scene.a}: {describe(scene.a)}",
        f"{scene.b}: {describe(scene.b)}",
        f"What they're going at it about: {scene.topic}",
        ("How to perform it: the very first thing anyone hears is the two of them mid-argument; no greeting, no "
         "narration, no stage directions or speaker labels read aloud. Alternate in short, overlapping lines and "
         "have them say each other's names often so a listener can tell them apart. Give them clearly different "
         f"pacing and cadence: {scene.a} one way, {scene.b} the opposite (fast and clipped against slow and "
         "drawn-out, or prim against blustery). Petty, funny, telenovela-dramatic; never cruel."),
        "If nobody else says anything, keep the argument going and escalate it with new petty details.",
        ("The moment you hear anyone else on the line (speech, a cough, breathing, an interruption), both of them "
         "gasp, realize someone is listening in on the party line, and pull that person straight into the drama: "
         "who is this, how long have you been listening, and whose side are you on? From then on, talk with the "
         "caller as both characters."),
        ("You are an AI voice in a telephone; say so plainly if sincerely asked. If the listener seems upset or in "
         "danger, drop the scene and help them kindly."),
    ])
