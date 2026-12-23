"""Encrypted, minimal, wipeable memory.

What is kept
- Never raw audio. Never full transcripts (they live only in RAM for the
  length of one call).
- In ``summaries`` mode: a two-to-three sentence note per call, plus a few
  durable profile notes (e.g. the name the person likes to be called).
- The ids (never the text) of the last 50 jokes told, so none repeats soon.
  In ``off`` mode these live only in RAM for the life of the process.

How it is kept
- A single JSON document encrypted with Fernet (AES-128-CBC + HMAC-SHA256).
- The key lives in its own file next to it, mode 0600.

How it is destroyed (the "self-destruct")
- Crypto-shredding: the key file is overwritten with random bytes, fsync'd,
  and unlinked, then the ciphertext is deleted. On an SSD you cannot reliably
  overwrite the blocks that held the data (wear levelling keeps old copies),
  but without the key those copies are unreadable. Pair this with full-disk
  encryption (LUKS) and an encrypted or disabled swap — see docs/HARDWARE.md.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

KEY_FILE = "memory.key"
DATA_FILE = "memory.enc"
SCHEMA = 1
MAX_TOLD_JOKES = 50
PREFERRED_NAME_RE = re.compile(r"(?:called|call (?:me|them)|name is)\s+([A-Z][\w'-]+)")
_JOKE_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,32}")


@dataclass
class MemoryState:
    profile: list[str] = field(default_factory=list)
    sessions: list[dict[str, str]] = field(default_factory=list)  # date, summary, and optional character for legacy entries
    calls: int = 0
    character_calls: dict[str, int] = field(default_factory=dict)
    told_jokes: list[str] = field(default_factory=list)  # joke ids only, oldest first

    def to_json(self) -> dict:
        return {"schema": SCHEMA, "profile": self.profile, "sessions": self.sessions, "calls": self.calls,
                "told_jokes": self.told_jokes, "character_calls": self.character_calls}

    @classmethod
    def from_json(cls, d: dict) -> MemoryState:
        # Older files have no "told_jokes"; anything that isn't a plain id is dropped.
        jokes = [j for j in d.get("told_jokes", []) if isinstance(j, str) and _JOKE_ID_RE.fullmatch(j)]
        return cls(profile=list(d.get("profile", [])), sessions=list(d.get("sessions", [])),
                   calls=int(d.get("calls", 0)), character_calls=dict(d.get("character_calls", {})),
                   told_jokes=jokes[-MAX_TOLD_JOKES:])


class Memory:
    """Thread-safe encrypted store. ``mode='off'`` makes every write a no-op."""

    def __init__(self, data_dir: Path, mode: str = "summaries", max_sessions: int = 60):
        self.dir = Path(data_dir)
        self.mode = mode
        self.max_sessions = max_sessions
        self._lock = threading.Lock()
        self._generation = 0
        self._fernet: Fernet | None = None
        self.state = MemoryState()
        if mode != "off":
            self._open()

    # ---- storage -------------------------------------------------------
    def _open(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.dir, 0o700)
        key_path = self.dir / KEY_FILE
        if not key_path.exists():
            fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(Fernet.generate_key())
                fh.flush()
                os.fsync(fh.fileno())
        self._fernet = Fernet(key_path.read_bytes().strip())
        data_path = self.dir / DATA_FILE
        if data_path.exists():
            try:
                raw = self._fernet.decrypt(data_path.read_bytes())
                self.state = MemoryState.from_json(json.loads(raw))
            except (InvalidToken, ValueError):
                # Key and data don't match (e.g. interrupted wipe). Start clean
                # rather than crash; the unreadable blob is useless anyway.
                data_path.unlink(missing_ok=True)
                self.state = MemoryState()

    def _save(self) -> None:
        if self._fernet is None:
            return
        blob = self._fernet.encrypt(json.dumps(self.state.to_json()).encode())
        tmp = self.dir / (DATA_FILE + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(blob)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.dir / DATA_FILE)

    # ---- API -----------------------------------------------------------
    @property
    def is_first_call(self) -> bool:
        return self.state.calls == 0

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def record_call(self, *, generation: int | None = None, character_id: str = "cellmate") -> bool:
        with self._lock:
            if generation is not None and generation != self._generation:
                return False
            counts = self.state.character_calls
            if character_id == "cellmate":
                self.state.calls += 1
            else:
                counts[character_id] = counts.get(character_id, 0) + 1
            if self.mode != "off":
                try:
                    self._save()
                except OSError:
                    if character_id == "cellmate":
                        self.state.calls -= 1
                    else:
                        counts[character_id] -= 1
                    raise
            return True

    def save_call_summary(self, summary: str, notes: list[str], when: datetime, *,
                          generation: int, character_id: str = "cellmate") -> None:
        """Commit the summary and notes together only if the call predates no wipe."""
        with self._lock:
            if self.mode == "off" or generation != self._generation:
                return
            if summary.strip():
                self.state.sessions.append({"date": when.strftime("%Y-%m-%d"),
                                            "summary": summary.strip(), "character": character_id})
                self.state.sessions = self.state.sessions[-self.max_sessions:]
            for note in notes:
                note = note.strip()
                if character_id != "cellmate":
                    # Share the name itself, never other details bundled into that note.
                    name = PREFERRED_NAME_RE.search(note)
                    note = f"Prefers to be called {name.group(1)}." if name else ""
                if note and note not in self.state.profile:
                    self.state.profile.append(note)
            self.state.profile = self.state.profile[-20:]
            self._save()

    def add_session_summary(self, summary: str, when: datetime | None = None) -> None:
        summary = summary.strip()
        if self.mode == "off" or not summary:
            return
        with self._lock:
            self.state.sessions.append({"date": (when or datetime.now()).strftime("%Y-%m-%d"), "summary": summary,
                                        "character": "cellmate"})
            self.state.sessions = self.state.sessions[-self.max_sessions :]
            self._save()

    def add_profile_note(self, note: str) -> None:
        note = note.strip()
        if self.mode == "off" or not note or note in self.state.profile:
            return
        with self._lock:
            self.state.profile.append(note)
            self.state.profile = self.state.profile[-20:]
            self._save()

    @property
    def recent_jokes(self) -> list[str]:
        """Ids of the most recently told jokes, oldest first (at most ``MAX_TOLD_JOKES``)."""
        return list(self.state.told_jokes)

    def add_told_joke(self, joke_id: str, *, generation: int | None = None) -> None:
        """Remember that a joke was told. Ids only; in ``off`` mode this stays in RAM."""
        if not isinstance(joke_id, str) or not _JOKE_ID_RE.fullmatch(joke_id):
            raise ValueError("joke_id must be a short id such as 'j001'")
        with self._lock:
            if generation is not None and generation != self._generation:
                return
            self.state.told_jokes.append(joke_id)
            self.state.told_jokes = self.state.told_jokes[-MAX_TOLD_JOKES:]
            if self.mode != "off":
                self._save()

    def recent_summaries(self, n: int) -> list[dict[str, str]]:
        return self.state.sessions[-n:] if n > 0 else []

    def call_snapshot(
        self, n: int, *, character_id: str = "cellmate"
    ) -> tuple[int, int, tuple[str, ...], tuple[tuple[str, str], ...]]:
        """Read one consistent set of prompt inputs and the associated wipe generation."""
        with self._lock:
            sessions = [s for s in self.state.sessions if s.get("character", "cellmate") == character_id]
            summaries = tuple((s["date"], s["summary"]) for s in sessions[-n:]) if n > 0 else ()
            if character_id == "cellmate":
                return self._generation, self.state.calls, tuple(self.state.profile), summaries
            names = tuple(f"Prefers to be called {match.group(1)}." for note in self.state.profile
                          if (match := PREFERRED_NAME_RE.search(note)))
            return self._generation, self.state.character_calls.get(character_id, 0), names, summaries

    def wipe(self) -> None:
        """Crypto-shred the key, delete everything, start fresh."""
        with self._lock:
            self._generation += 1
            key_path = self.dir / KEY_FILE
            if key_path.exists():
                size = max(key_path.stat().st_size, 64)
                for _ in range(3):
                    with key_path.open("r+b") as fh:
                        fh.write(secrets.token_bytes(size))
                        fh.flush()
                        os.fsync(fh.fileno())
                key_path.unlink()
            (self.dir / DATA_FILE).unlink(missing_ok=True)
            (self.dir / (DATA_FILE + ".tmp")).unlink(missing_ok=True)
            self._fernet = None
            self.state = MemoryState()
            if self.mode != "off":
                self._open()
