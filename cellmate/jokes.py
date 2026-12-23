"""The joke book: a fixed, vetted set of clean jokes and riddles.

The language model is not trusted to invent jokes (it tends to ramble and
forget the punchline), so when the caller asks for one we pick from
``data/jokes.jsonl`` instead. Everything here is deterministic apart from the
random choice, which takes an injectable ``random.Random``.

Privacy: nothing in this module logs or stores joke text or anything the
caller said. Only joke ids are remembered (see ``Memory.add_told_joke``).
"""

from __future__ import annotations

import json
import math
import random
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_JOKES_PATH = Path(__file__).resolve().parent.parent / "data" / "jokes.jsonl"

KINDS = ("pun", "one-liner", "riddle", "observational")
RECENT_LIMIT = 50  # no joke repeats within this many tellings
MAX_TEXT_WORDS = 25
MAX_RIDDLE_WORDS = 20

_ID_RE = re.compile(r"j\d{3,4}")
# Plain speakable ASCII only: no digits (numbers in words), no markdown, no emoji.
_SPEAKABLE_RE = re.compile(r"[A-Za-z ,.'?!\-]+")


class JokeBookError(ValueError):
    """The joke file is malformed. The message says which line and why."""


@dataclass(frozen=True)
class Joke:
    id: str
    kind: str
    text: str = ""
    question: str = ""
    answer: str = ""

    @property
    def is_riddle(self) -> bool:
        return self.kind == "riddle"


def _words(s: str) -> int:
    return len(s.split())


def _check_speakable(where: str, field_name: str, value: object, max_words: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise JokeBookError(f"{where}: '{field_name}' must be a non-empty string")
    value = value.strip()
    if not _SPEAKABLE_RE.fullmatch(value):
        raise JokeBookError(f"{where}: '{field_name}' has characters that can't be spoken plainly "
                            "(digits, markdown, emoji or symbols)")
    if _words(value) > max_words:
        raise JokeBookError(f"{where}: '{field_name}' is {_words(value)} words; the limit is {max_words}")
    return value


def load_jokes(path: Path | str = DEFAULT_JOKES_PATH) -> list[Joke]:
    """Read and validate the joke book. Raises ``JokeBookError`` on any problem."""
    path = Path(path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as e:
        raise JokeBookError(f"cannot read joke book {path}: {e}") from e
    jokes: list[Joke] = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        where = f"{path.name} line {n}"
        try:
            d = json.loads(line)
        except json.JSONDecodeError as e:
            raise JokeBookError(f"{where}: not valid JSON ({e.msg})") from e
        if not isinstance(d, dict):
            raise JokeBookError(f"{where}: expected a JSON object")
        jid = d.get("id")
        if not isinstance(jid, str) or not _ID_RE.fullmatch(jid):
            raise JokeBookError(f"{where}: id must look like 'j001'")
        if jid in seen_ids:
            raise JokeBookError(f"{where}: duplicate id {jid}")
        kind = d.get("kind")
        if kind not in KINDS:
            raise JokeBookError(f"{where}: kind must be one of {', '.join(KINDS)}")
        if kind == "riddle":
            if "text" in d:
                raise JokeBookError(f"{where}: a riddle has 'question' and 'answer', not 'text'")
            q = _check_speakable(where, "question", d.get("question"), MAX_RIDDLE_WORDS)
            a = _check_speakable(where, "answer", d.get("answer"), MAX_RIDDLE_WORDS)
            joke = Joke(id=jid, kind=kind, question=q, answer=a)
            key = _norm(q)
        else:
            if "question" in d or "answer" in d:
                raise JokeBookError(f"{where}: only riddles have 'question' and 'answer'")
            t = _check_speakable(where, "text", d.get("text"), MAX_TEXT_WORDS)
            joke = Joke(id=jid, kind=kind, text=t)
            key = _norm(t)
        if key in seen_texts:
            raise JokeBookError(f"{where}: duplicate joke text")
        seen_ids.add(jid)
        seen_texts.add(key)
        jokes.append(joke)
    if not jokes:
        raise JokeBookError(f"{path.name}: no jokes found")
    return jokes


# ---- request detection ---------------------------------------------------

def _norm(text: str) -> str:
    """Lower-case, drop apostrophes (don't -> dont), turn other punctuation into spaces."""
    t = text.lower().replace("’", "'").replace("'", "")
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


_NOUN = r"(?:jokes?|riddles?|gags?)"
_FILLER = (r"(?:me|us|you|ya|a|an|another|some|any|good|funny|great|new|little|quick|clean|silly|corny|short|"
           r"nice|real|your|best|favorite|favourite|other|more|one|of|the|again|old|cute|fresh|with)")
_ASK_VERB = (r"(?:tell|give|hit|share|got|gotta|have|know|hear|heard|need|want|wanna|"
             r"(?:id|would|wed) like|how about|what about|try)")

_POSITIVE = [
    # "tell me a joke", "got any jokes", "do you know any jokes", "know a good riddle"
    re.compile(rf"\b{_ASK_VERB}(?:\s+{_FILLER}){{0,4}}\s+{_NOUN}\b"),
    re.compile(r"\bmake (?:me|us) (?:laugh|chuckle|giggle)\b"),
    re.compile(r"\b(?:tell|give) (?:me|us) something funny\b"),
    re.compile(r"\bsay something funny\b"),
    re.compile(r"\b(?:could use|need|want) a (?:good )?laugh\b"),
    re.compile(r"\briddle me\b"),
    # a bare "joke please" / "a riddle?"
    re.compile(rf"^(?:(?:ok|okay|so|please|um|uh)\s+)*(?:a |another |one more )?{_NOUN}(?: please| time)?$"),
]

_NEGATIVE = [
    # "I don't want a joke", "don't tell me a joke" -- but not "don't you know any jokes"
    re.compile(rf"\b(?:dont|do not|didnt|did not|wont|will not|never|cant|cannot)\s+(?!you\b|ya\b)"
               rf"(?:\w+\s+){{0,2}}?(?:tell|want|need|like|hear|make|know|have|got)\b"
               rf"(?:\s+\w+){{0,4}}?\s+(?:{_NOUN}|laugh|funny)\b"),
    re.compile(rf"\bno (?:more )?{_NOUN}\b"),
    re.compile(rf"\b(?:stop|quit|enough|without|tired of|sick of)\b(?:\s+\w+){{0,3}}?\s+(?:{_NOUN}|joking)\b"),
    re.compile(r"\bnot (?:in the mood|now)\b"),
    # the caller offering a joke of their own: "I've got a joke", "here's a riddle", "did you hear the one"
    re.compile(rf"\b(?:i|ive|we|weve)\s+(?:got|have|know|heard)\b(?:\s+\w+){{0,3}}\s+{_NOUN}\b"),
    re.compile(rf"\bheres (?:a|one|another|my)(?:\s+\w+){{0,2}}\s+{_NOUN}\b|\bheres one\b"),
    re.compile(r"\bdid you hear\b"),
]

# Short follow-ups that only mean "another joke" right after we told one.
# Matched against a whole clause, so "one more thing" / "another one of those days" never count.
_FOLLOW_UP = re.compile(
    r"(?:(?:ok|okay|alright|all right|yes|yeah|yep|sure|oh|ha|haha|hahaha|hah|heh|good one|nice|"
    r"come on|go on|please)\s+)*"
    r"(?:(?:tell|give|hit) (?:me|us) |(?:lets hear|do|got|you got|have you got|tell|give me) )?"
    r"(?:another(?: one)?|one more(?: time)?|more|a (?:better|different|new|funnier) one|"
    r"any more|anymore|got any more|hit me again|keep (?:em|them) coming)"
    r"(?:\s+(?:please|then|now|one))?"
)


def is_joke_request(text: str, after_joke: bool = False) -> bool:
    """True if ``text`` asks Cellmate for a joke or riddle.

    ``after_joke`` should be True when Cellmate's previous turn was a joke; only then do
    bare follow-ups such as "another one" or "one more" count.
    """
    for clause in re.split(r"[.!?,;:\n]+", text or ""):
        c = _norm(clause)
        if not c or any(p.search(c) for p in _NEGATIVE):
            continue
        if any(p.search(c) for p in _POSITIVE):
            return True
        if after_joke and _FOLLOW_UP.fullmatch(c):
            return True
    return False


# ---- choosing ------------------------------------------------------------

class JokeTeller:
    """Picks jokes uniformly at random, never repeating one within the last ``RECENT_LIMIT``."""

    def __init__(self, jokes: Sequence[Joke], rng: random.Random | None = None,
                 recent: Iterable[str] = (), recent_limit: int = RECENT_LIMIT):
        if not jokes:
            raise ValueError("JokeTeller needs at least one joke")
        self.jokes = list(jokes)
        self.by_id = {j.id: j for j in self.jokes}
        self.rng = rng or random.Random()
        self.recent_limit = recent_limit
        self.recent: list[str] = list(recent)[-recent_limit:]

    def pick(self, recent_ids: Sequence[str] | None = None) -> Joke:
        """Choose a joke not among the last ``recent_limit`` told (oldest first in ``recent_ids``).

        Falls back to the least recently told joke if every one has been told recently.
        """
        recent = list(self.recent if recent_ids is None else recent_ids)[-self.recent_limit:]
        last_seen = {jid: i for i, jid in enumerate(recent)}
        fresh = [j for j in self.jokes if j.id not in last_seen]
        if fresh:
            return self.rng.choice(fresh)
        return min(self.jokes, key=lambda j: last_seen[j.id])

    def remember(self, joke_id: str) -> None:
        self.recent.append(joke_id)
        del self.recent[: -self.recent_limit]

    def opening(self, joke: Joke) -> str:
        return opening(joke, self.rng)

    def answer_reply(self, joke: Joke, guess_text: str) -> str:
        return answer_reply(joke, guess_text, self.rng)


# ---- speaking ------------------------------------------------------------

INVITATIONS = ("Take a guess.", "Any idea?", "What do you reckon?", "Care to take a crack at it?",
               "Got a guess?", "Want to try?")
CORRECT_LINES = ("You got it!", "That's it!", "Right you are!", "Bingo!", "Spot on!")
WRONG_LINES = ("Good try.", "Not quite.", "Nice guess, but no.", "Close, but not it.", "Good guess, but no.")
GIVE_UP_LINES = ("Here it is.", "Here's the answer.", "I'll tell you.", "Here you go.")

_GIVE_UP = re.compile(
    r"\b(?:i give up|give up|i give|tell me|you tell me|no idea|i have no idea|dont know|do not know|dunno|"
    r"no clue|not a clue|beats me|you got me|youve got me|what is it|whats the answer|what is the answer|"
    r"just tell|not sure|i pass|pass|stumped|i dont get it|search me|havent a clue)\b"
)

_STOPWORDS = frozenset(
    [
        "a", "an", "the", "it", "its", "is", "was", "were", "be", "he", "his", "she", "her", "they", "theyd",
        "theyre", "their", "them", "you", "your", "i", "im", "me", "my", "we", "our", "of", "in", "on", "at", "to",
        "for", "with", "and", "or", "but", "so", "too", "just", "nothing", "because", "cause", "case", "got", "get",
        "had", "has", "have", "do", "dont", "does", "did", "not", "no", "very", "many", "much", "that", "this",
        "what", "who", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "up", "down",
        "out", "off", "there", "here", "each", "other", "left", "right", "live", "know",
    ]
)


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def answer_keywords(joke: Joke) -> set[str]:
    """The words in a riddle's answer that a guess needs to contain."""
    words = {_stem(w) for w in _norm(joke.answer).split() if w not in _STOPWORDS}
    return words or {_stem(w) for w in _norm(joke.answer).split()}


def guess_is_right(joke: Joke, guess_text: str) -> bool:
    """Generous: at least half of the answer's key words (rounded up) appear in the guess."""
    keys = answer_keywords(joke)
    guess = {_stem(w) for w in _norm(guess_text or "").split()}
    return len(keys & guess) >= math.ceil(len(keys) / 2)


def opening(joke: Joke, rng: random.Random | None = None) -> str:
    """What to say first: the riddle question and an invitation to guess, or the whole joke."""
    if not joke.is_riddle:
        return joke.text
    return f"{joke.question} {(rng or random).choice(INVITATIONS)}"


def answer_reply(joke: Joke, guess_text: str, rng: random.Random | None = None) -> str:
    """The reveal after the caller's guess (or a give-up)."""
    if not joke.is_riddle:
        return joke.text
    r = rng or random
    if guess_text and guess_is_right(joke, guess_text):
        lead = r.choice(CORRECT_LINES)
    elif not _norm(guess_text or "") or _GIVE_UP.search(_norm(guess_text)):
        lead = r.choice(GIVE_UP_LINES)
    else:
        lead = r.choice(WRONG_LINES)
    return f"{lead} {joke.answer}"
