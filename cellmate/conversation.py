"""One phone call, independent of audio.

Both the voice loop (app.py) and the text simulator (``cellmate chat``) drive
this class, so everything that matters — safety, memory, prompting, sentence
chunking — is testable without a microphone.
"""

from __future__ import annotations

import logging
import random
import re
import threading
from collections import deque
from collections.abc import Iterator
from datetime import datetime

from .config import Config
from .jokes import JokeTeller, is_joke_request, load_jokes
from .llm import LLM, Message
from .memory import PREFERRED_NAME_RE, Memory
from .safety import SAFETY_MODE_INSTRUCTIONS, Level, crisis_message, output_is_unsafe, screen
from .timing import TurnTimer

log = logging.getLogger(__name__)

VOICE_HANGUP = re.compile(r"good\s*bye[\s,]+for\s+now[.!?,…]*", re.IGNORECASE)
FAREWELL = "Thanks for calling I am really glad you called, hope to talk again soon, take care!"

FORGET = re.compile(
    r"\b(?:forget (?:this|that|today|this (?:call|conversation)|what i (?:just )?said|everything i (?:just )?said)"
    r"|dont (?:remember|save|keep) (?:this|that|any of this)|off the record)\b",
    re.IGNORECASE,
)

SAFE_FALLBACK = (
    "I'd rather not go there. What I care about is how you're doing right now. "
    "Are you somewhere safe at this moment?"
)

SUMMARY_PROMPT = """\
You write private memory notes for a voice companion device. Read the call
transcript and reply in exactly this format:

SUMMARY: <two or three plain sentences: what the person talked about, how they
seemed, anything they said they would try. No quotes. No diagnosis.>
NOTES:
- <a durable fact the person stated about themselves, e.g. "Prefers to be called Sam."; omit the NOTES lines if none>

Rules: never record details of self-harm methods, never record other people's
private details beyond first names, never invent anything.
"""

# Sentence-final punctuation, with any closing quotes/brackets that belong to the sentence.
_TERMINAL = re.compile(r"[.!?\u2026]+[\"'\u201d\u2019)\]\u00bb]*")
_SENTENCE_FINAL = re.compile(r"[.!?\u2026][\"'\u201d\u2019)\]\u00bb]*\s*$")
# Reserve the longer reply budget for stories and requests for more detail.
_LONG_REQUEST = re.compile(
    r"\b(?:tell me (?:a |another )?(?:story|tale)|story about|a story|explain|tell me more|"
    r"go into detail|in more detail|walk me through|teach me|describe)\b|"
    r"^(?:how (?:does|do i|do we)|why (?:does|do|did)|what(?:'s| is) the difference between)\b",
    re.IGNORECASE)
# Opening interjections that turn into tics if every reply starts with one. Only matched when
# followed by punctuation, so "Well done!" and "Say what you mean" are left alone.
_INTERJECTION = re.compile(r"^(?:well,?\s+now|well|say|good heavens|i'll tell you)\s*[,.!\u2014-]+\s*", re.IGNORECASE)
_CLOSERS = "\"'\u201d\u2019)]\u00bb"
_OPENERS = "\"'\u201c\u2018([\u00ab"
# A "." after these never ends a sentence: the word they belong to follows.
_NEVER_FINAL = frozenset({"mr", "mrs", "ms", "dr", "prof", "st", "mt", "vs", "v", "e.g", "i.e", "cf", "approx"})
# These can end a sentence ("...by 5 p.m. Then"), so they do only when a capitalised word follows.
_MAYBE_FINAL = frozenset({"etc", "jr", "sr", "inc", "ltd", "co"})
_DOTTED = re.compile(r"(?:[A-Za-z]\.)+[A-Za-z]")  # a.m, p.m, U.S, A.I
_INITIAL = re.compile(r"[A-HJ-Z]")  # "J. K. Rowling"; "I." is a word, not an initial


def _is_boundary(buf: str, m: re.Match[str]) -> bool | None:
    """Does the punctuation run ``m`` end a sentence? ``None``: can't tell until more text arrives."""
    end = m.end()
    if end == len(buf):
        return None  # "3." may become "3.5"; "Dr." may be followed by " Smith"
    if not buf[end].isspace():
        return False  # "3.5", "e.g", "example.com", "well...maybe"
    punct = m.group().rstrip(_CLOSERS)
    before = buf[: m.start()].split()
    word = before[-1].lstrip(_OPENERS) if before else ""
    ellipsis = "\u2026" in punct or ".." in punct
    need_upper = False
    if "!" in punct or "?" in punct:
        pass
    elif ellipsis:
        need_upper = True  # "well... maybe" continues; "a long day... Anyway" doesn't
    else:
        if word.lower() in _NEVER_FINAL or _INITIAL.fullmatch(word):
            return False
        need_upper = word.lower() in _MAYBE_FINAL or bool(_DOTTED.fullmatch(word))
    i = end
    while i < len(buf) and buf[i].isspace():
        i += 1
    while i < len(buf) and buf[i] in _OPENERS:
        i += 1
    if i == len(buf):
        return None
    c = buf[i]
    if c.islower():
        return False  # '"Why?" she asked.', or an abbreviation we don't know ("min. walk")
    if need_upper:
        if not c.isupper():
            return False
        if ellipsis and c == "I":
            if i + 1 == len(buf):
                return None
            if not buf[i + 1].isalpha():
                return False  # "Well... I don't know" is one thought
    return True


def split_sentences(chunks: Iterator[str], min_chars: int = 24, first_min_chars: int = 8) -> Iterator[str]:
    """Re-chunk a token stream into whole sentences for the TTS engine.

    Kokoro shapes intonation per synthesized chunk, so a chunk always ends at a real sentence
    boundary (".", "!", "?", or an ellipsis followed by a new sentence), never mid-sentence. The
    first chunk is the first complete sentence of ``first_min_chars`` or more, so a short
    opening like "Oh, that's rough." is spoken on its own while the model is still writing.
    Later chunks are one or more whole sentences totalling ``min_chars`` or more: a very short
    sentence ("Okay.") is joined with the next rather than synthesized alone, which avoids an
    isolated, clipped intonation contour and per-chunk overhead without ever cutting a sentence.

    Abbreviations ("Dr.", "e.g.", "p.m."), initials, decimals ("3.5", "$4.99") and an ellipsis
    that continues the sentence are not boundaries. A boundary is only accepted once the text
    after it has arrived, since tokens split anywhere ("Dr" + ". Smith", "3" + "." + "5").
    Whatever remains when the stream ends is flushed as the last chunk.
    """
    buf = ""
    scan = 0  # every punctuation run before this index is settled: not a boundary, or too short
    first = True
    for piece in chunks:
        buf += piece
        while m := _TERMINAL.search(buf, scan):
            verdict = _is_boundary(buf, m)
            if verdict is None:
                break
            scan = m.end()
            if not verdict:
                continue
            sentence = buf[: m.end()].strip()
            if len(sentence) < (first_min_chars if first else min_chars):
                continue
            first = False
            yield sentence
            buf, scan = buf[m.end():], 0
    tail = buf.strip()
    if tail:
        yield tail


_CURLY = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
                        "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"'})
# An em/en dash between two words is a spoken pause; ranges like "3–5" are left alone.
_WORD_DASH = re.compile(r"(?<=[^\W\d_])\s*[\u2013\u2014]\s*(?=[^\W\d_])")


def clean_for_speech(text: str) -> str:
    """Strip markup a TTS engine would read aloud literally."""
    text = text.translate(_CURLY)
    text = _WORD_DASH.sub(", ", text)
    text = re.sub(r"[*_`#>]+", "", text)
    text = re.sub(r"^\s*(?:[-•]|\d+[.)])\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


class Conversation:
    def __init__(self, cfg: Config, llm: LLM, memory: Memory, system_prompt: str, *,
                 character_id: str = "cellmate", greetings: tuple[str, ...] = ()):
        self.cfg = cfg
        self.llm = llm
        self.memory = memory
        self.character_id = character_id
        self.greetings = greetings
        self._memory_generation, self._call_count, self._profile, self._summaries = (
            memory.call_snapshot(cfg.memory.max_summaries_in_prompt, character_id=character_id)
        )
        self.system_prompt = system_prompt
        self.history: list[Message] = []
        self.safety_mode = False
        self.crisis_count = 0
        self.forget = False
        self.started = datetime.now()
        self.first_call = self._call_count == 0
        self.ended_by_voice = False
        self._call_recorded = False
        self.opening: str | None = None  # what we said on pickup; set by greeting()
        self._cancel = threading.Event()
        self._concern = False  # distress heard this turn
        self.timer: TurnTimer | None = None  # set per turn by the caller to collect latency marks
        # Long calls: history is kept whole until the context nears llm.history_tokens, then trimmed
        # once, in one chunk, with a running summary of what was dropped.
        self.running_summary: str | None = None
        self.context_tokens = 0  # size of the last prompt + reply, from the server (or an estimate)
        self._lock = threading.Lock()  # guards history / running_summary against the maintenance thread
        self._turn_seq = 0  # bumped when the person's next turn starts; maintenance yields to it
        self._after_joke = False  # the previous reply was a joke (or a riddle's answer)
        self._pending_riddle = None  # a riddle asked, waiting for the caller's guess
        self._joke_followup = False  # this turn reacts to a joke: the model gets one short line
        self._last_ended_question = False  # replies may end in a question at most every other turn
        self._recent_openers: deque[bool] = deque(maxlen=4)  # did each of the last 4 replies open with an interjection?

    def cancel(self) -> None:
        """Hang-up: stop generating as soon as possible."""
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def memory_current(self) -> bool:
        return self._memory_generation == self.memory.generation

    def _tokens(self, max_tokens: int | None = None) -> Iterator[str]:
        stream = self.llm.stream(self.messages(), max_tokens)
        timer = self.timer
        try:
            for tok in stream:
                if self._cancel.is_set():
                    return
                if timer:
                    timer.mark("first_token")
                yield tok
        finally:
            t = getattr(self.llm, "last_timings", None) or {}
            if timer:
                timer.note(prompt_n=t.get("prompt_n"), cache_n=t.get("cache_n"), prompt_ms=t.get("prompt_ms"))
            if t.get("prompt_n") is not None:
                self.context_tokens = int(t.get("prompt_n", 0)) + int(t.get("cache_n", 0)) + int(t.get("predicted_n", 0))
            close = getattr(stream, "close", None)
            if close:
                close()  # drops the HTTP stream; llama-server stops generating

    # ---- prompting -----------------------------------------------------
    def preferred_name(self) -> str | None:
        for note in self._profile:
            m = PREFERRED_NAME_RE.search(note)
            if m:
                return m.group(1)
        return None

    def _system(self) -> str:
        """The system message stays stable until an explicit history trim.

        Ordered from most to least stable across calls (prompt, notes, opening line, clock) so a
        pre-warmed prefix from the last hang-up is reused as far as possible.
        """
        parts = [self.system_prompt.replace("{name}", self.cfg.persona_name)]
        if self._profile or self._summaries:
            lines = ["PRIVATE NOTES FROM EARLIER CALLS (for continuity; do not recite them):"]
            lines += [f"- {p}" for p in self._profile]
            lines += [f"- {date}: {summary}" for date, summary in self._summaries]
            parts.append("\n".join(lines))
        elif self.first_call:
            parts.append("This is the very first call. You don't know this person yet.")
        if self.opening:
            # Kept out of history: some chat templates need the first non-system message to be the user's.
            parts.append(f'You opened this call by saying: "{self.opening}" '
                         "Don't repeat the opening line or introduce yourself again. "
                         "If the person asks who you are, answer in a few of your own words.")
        parts.append(f"Today is {self.started:%A, %B %-d, %Y}. It is {self.started:%-I:%M %p}.")
        if self.running_summary:
            # Last, so trimming a long call only changes the end of the system prompt.
            parts.append("EARLIER IN THIS CALL (older turns are no longer shown; this is what they covered): "
                         + self.running_summary)
        return "\n\n".join(parts)

    def _turn_hint(self) -> str | None:
        """Per-turn instructions. Sent after the history so they never change the cached prefix."""
        if self.safety_mode:
            return SAFETY_MODE_INSTRUCTIONS
        if self._concern:
            return ("The person sounds distressed right now. Slow down, reflect what you heard, "
                    "and gently check how they're doing before offering anything.")
        if self._joke_followup:
            return ("The person is reacting to the joke you just told. Reply with one short, natural line "
                    "of under twelve words; don't explain the joke or tell another.")
        if self._last_ended_question:
            return "End this reply with a statement, not a question."
        return None

    def _no_question_ending(self) -> bool:
        """Last reply ended in a question, so this one must not (never in safety or distress mode)."""
        return self._last_ended_question and not self.safety_mode and not self._concern

    def _window(self, next_user: bool = False) -> list[Message]:
        """The history sent to the model, always starting with a user message (some chat templates
        require that). It no longer slides turn by turn: a sliding window changes the prompt's
        prefix every turn and forces llama-server to re-read the whole history (26-30 s on this
        NUC). It is trimmed only by ``maintain()``, in one chunk, when the context is nearly full.

        ``next_user`` is accepted for callers that build the next request's prefix; the window is
        the same either way now.
        """
        w = list(self.history)
        while w and w[0]["role"] != "user":
            w = w[1:]
        return w

    def messages(self) -> list[Message]:
        msgs = [{"role": "system", "content": self._system()}] + self._window()
        hint = self._turn_hint()
        if hint:
            msgs.append({"role": "system", "content": hint})
        return msgs

    def prewarm(self) -> None:
        """Have the model server process this call's system prompt now, before anyone speaks."""
        if self.cancelled:
            return
        if self.opening is None:
            self.greeting()
        self.llm.prewarm([{"role": "system", "content": self._system()}])

    def preread(self) -> None:
        """After a reply has been spoken: have the model server read the conversation so far,
        including that reply, while the person is talking. The next turn then only has to
        process their new words. No-op before the first exchange or after hang-up.
        """
        if self._cancel.is_set() or not self.history:
            return
        with self._lock:
            msgs = [{"role": "system", "content": self._system()}] + self._window(next_user=True)
        if not self.cancelled:
            self.llm.prewarm(msgs)

    # ---- long calls ------------------------------------------------------
    @staticmethod
    def _estimate_tokens(messages: list[Message]) -> int:
        """Rough token count (about 3.5 characters per token, plus per-message overhead)."""
        return sum(len(m["content"]) // 3 + 6 for m in messages)

    def _context_size(self) -> int:
        est = self._estimate_tokens([{"role": "system", "content": self._system()}] + self.history)
        return max(self.context_tokens, est)

    def _keep_from(self) -> int:
        """Index of the first history message kept after a trim: the most recent whole exchanges
        that fit in llm.history_keep_tokens (at least the last exchange), starting on a user turn."""
        budget = self.cfg.llm.history_keep_tokens
        i, used = len(self.history), 0
        while i > 0:
            j = i - 1
            while j > 0 and self.history[j]["role"] != "user":
                j -= 1
            cost = self._estimate_tokens(self.history[j:i])
            if used and used + cost > budget:
                break
            used += cost
            i = j
            if i == 0:
                break
        return i

    _SUMMARY_REQUEST = (
        "[Private note for yourself, not part of the call and not spoken: in two or three plain "
        "sentences, summarise what the person has talked about so far in this call, including "
        "anything under EARLIER IN THIS CALL, so you can keep the thread when older turns are "
        "removed. Third person, no quotes, no diagnosis, no advice.]")

    def maintain(self) -> None:
        """Run after each spoken reply, in the background, while the person talks.

        Normally this is just the pre-read. When the context is nearly full
        (llm.history_tokens), it first asks the model for a running summary (the request
        extends the already-cached conversation, so only the instruction is new), then drops
        the older turns in one chunk and pre-reads the shorter conversation. The person's
        turn always wins: if they start talking again before the summary is back, the trim is
        abandoned and the full, still-cached history is used; it is retried after the next reply.
        """
        if self._cancel.is_set() or not self.history:
            return
        if self._context_size() < self.cfg.llm.history_tokens:
            self.preread()
            return
        with self._lock:
            seq = self._turn_seq
            msgs = ([{"role": "system", "content": self._system()}] + self._window()
                    + [{"role": "user", "content": self._SUMMARY_REQUEST}])
        try:
            raw = self.llm.complete(msgs, max_tokens=120)
        except Exception:  # noqa: BLE001 — an optimisation; never break the call
            log.exception("running summary failed")
            return
        summary = _clean_running_summary(raw)
        with self._lock:
            if self._turn_seq != seq or self._cancel.is_set():
                log.info("history trim deferred: the next turn started first")
                return
            self._trim(summary)
        self.preread()

    def _trim(self, summary: str | None) -> None:
        """Drop older turns in one chunk (caller holds the lock)."""
        cut = self._keep_from()
        if cut <= 0:
            return
        dropped = len(self.history[:cut])
        if summary:
            self.running_summary = summary
        self.history = self.history[cut:]
        self.context_tokens = 0
        log.info("history trimmed: %d messages dropped, %d kept, summary %s",
                 dropped, len(self.history), "updated" if summary else "unchanged")


    # ---- call lifecycle -----------------------------------------------
    def greeting(self) -> str:
        """The words spoken on pickup. Remembered so the model doesn't introduce itself again."""
        if self.opening is None:
            self.opening = self._greeting_text()
        return self.opening

    FIRST_GREETING = ("Well, hello there, I'm Sam, I was expecting your call, "
                      "tell me what was the best part of your day so far?")
    GREETINGS = (
        "Here's looking at you, kid. What's on your mind?",
        "Well, nobody's perfect. What can I do for you?",
        "Go ahead, make my day. Tell me something interesting.",
        "Cellmate speaking. I'd tell you I was busy, but we both know I live in a telephone.",
        "Well, hello! You're caller number one. You're also caller number only.",
        "Thank goodness you called. I've been sitting here listening to the refrigerator hum.",
        "Well, hello there, friend. How's life treating you?",
        "Say, it's good to hear from you. What's on your mind?",
        "Hello there. Whatever's on your mind, we've got time.",
    )
    EASTER_EGG_GREETING = "Oh, for Pete's sake. I just got comfortable. Alright, what is it?"

    def _greeting_text(self) -> str:
        if self.greetings:
            hi = self.greetings[self._call_count % len(self.greetings)]
        elif self.first_call:
            hi = self.cfg.opening_line.strip() or self.FIRST_GREETING
        elif random.random() < 0.02:
            hi = self.EASTER_EGG_GREETING
        else:
            hi = self.GREETINGS[(self._call_count - 1) % len(self.GREETINGS)]
        if self.cfg.safety.disclose_every_session:
            hi += " Just your artificial intelligence companion, as always."
        return hi

    def respond(self, user_text: str) -> Iterator[str]:
        """Yield speakable sentences in reply to one utterance."""
        user_text = user_text.strip()
        if not user_text or self.cancelled:
            return
        with self._lock:
            self._turn_seq += 1  # background maintenance must yield to this turn
            # Hard ceiling (should not happen if maintenance keeps up): trim now, without a new summary.
            if self._context_size() >= self.cfg.llm.history_tokens + 1200:
                log.warning("history over the hard limit; trimming without a fresh summary")
                self._trim(None)
        if self.cfg.log_transcripts:
            log.info("user: %s", user_text)

        if VOICE_HANGUP.fullmatch(user_text):
            self.ended_by_voice = True
            if self.timer:
                self.timer.mark("first_chunk")
            yield FAREWELL
            return

        s = screen(user_text)
        if FORGET.search(user_text.replace("'", "").replace("’", "")):
            self._pending_riddle, self._after_joke = None, False
            self.forget = True
            if s.level < Level.CRISIS:
                reply = "Okay. Nothing from this call will be saved when you hang up. Keep going whenever you're ready."
                self.history += [{"role": "user", "content": user_text}, {"role": "assistant", "content": reply}]
                yield reply
                return

        if s.level >= Level.CRISIS:
            self._pending_riddle, self._after_joke = None, False  # a crisis ends any joke in progress
            log.warning("safety: %s (%s)", s.level.name, s.category)  # category only; never the words
            repeat = self.crisis_count > 0
            self.safety_mode = True
            self.crisis_count += 1
            scripted = crisis_message(s.category, self.cfg.safety.region, repeat=repeat)
            if self.timer:
                self.timer.mark("first_chunk")
            yield scripted
            if s.level == Level.METHOD:
                # The request never reaches the model, now or in later turns.
                self.history.append({"role": "user", "content": "[The person asked about a way to harm themselves.]"})
                self.history.append({"role": "assistant", "content": scripted})
                return
            # Let the model follow up gently, under safety-mode instructions.
            self.history.append({"role": "user", "content": user_text})
            yield from self._model_turn(prefix=scripted)
            return

        self._concern = s.level == Level.CONCERN
        if not self._concern:  # never answer distress with a canned joke
            joke_reply = self._joke_turn(user_text)
            if joke_reply:
                self.history += [{"role": "user", "content": user_text}, {"role": "assistant", "content": joke_reply}]
                if self.timer:
                    self.timer.mark("first_chunk")
                self._recent_openers.append(False)
                self._last_ended_question = joke_reply.rstrip().endswith("?")
                yield joke_reply
                return
        self._joke_followup = self._after_joke
        self._after_joke = False
        self.history.append({"role": "user", "content": user_text})
        try:
            yield from self._model_turn(long=bool(_LONG_REQUEST.search(user_text)),
                                        max_words=1 if self._joke_followup else None)  # one line only
        finally:
            self._joke_followup = False

    # ---- jokes -------------------------------------------------------------
    def _joke_turn(self, user_text: str) -> str | None:
        """A joke, a riddle, or a riddle's answer, spoken straight from the joke book (no model).
        Returns None when this turn isn't about a joke."""
        if self._pending_riddle is not None:
            riddle, self._pending_riddle = self._pending_riddle, None
            if not is_joke_request(user_text, after_joke=True):  # a new request skips the answer
                self._after_joke = True
                return _teller().answer_reply(riddle, user_text)
        if not is_joke_request(user_text, after_joke=self._after_joke):
            return None
        teller = _teller()
        joke = teller.pick(self.memory.recent_jokes)
        teller.remember(joke.id)
        self.memory.add_told_joke(joke.id, generation=self._memory_generation)
        log.info("joke told (%s)", joke.kind)  # kind only, never the text
        if joke.is_riddle:
            self._pending_riddle = joke
            self._after_joke = False
        else:
            self._after_joke = True
        return teller.opening(joke)

    def _model_turn(self, prefix: str = "", long: bool = False, max_words: int | None = None) -> Iterator[str]:
        spoken: list[str] = [prefix] if prefix else []
        raw: list[str] = []  # the model's own text, kept in history so it matches what the server cached
        replaced = False  # history must then hold what was actually said, not the raw text
        c = self.cfg.llm
        max_words = max_words or (c.max_words_long if long else c.max_words)
        words = 0
        first = True  # the next spoken sentence opens the reply
        opened_with_interjection = False
        no_question = self._no_question_ending()
        held_question: str | None = None  # a later question sentence, spoken only if more follows

        def tee() -> Iterator[str]:
            for tok in self._tokens(c.max_tokens_long if long else c.max_tokens):
                raw.append(tok)
                yield tok

        sentences = split_sentences(tee())
        try:
            for sentence in sentences:
                if self.cancelled:
                    return
                sentence = clean_for_speech(sentence)
                if not sentence:
                    continue
                if (getattr(self.llm, "last_finish_reason", None) == "length"
                        and not _SENTENCE_FINAL.search(sentence)):
                    replaced = True  # max_tokens cut it mid-sentence: never speak a fragment
                    log.info("reply ended mid-sentence at max_tokens; the fragment was not spoken")
                    break
                if self.safety_mode and output_is_unsafe(sentence):
                    log.warning("safety: model output blocked")
                    replaced = True
                    spoken.append(SAFE_FALLBACK)
                    yield SAFE_FALLBACK
                    break
                if first and (m := _INTERJECTION.match(sentence)):
                    if any(self._recent_openers):  # one of the last 4 replies already opened like this
                        replaced = True
                        sentence = sentence[m.end():].strip()
                        if not sentence:  # "Good heavens." on its own: drop it
                            continue
                        sentence = sentence[0].upper() + sentence[1:]
                    else:
                        opened_with_interjection = True
                if held_question:
                    spoken.append(held_question)
                    yield held_question
                    words += len(held_question.split())
                    held_question = None
                if no_question and not first and sentence.rstrip("\"')\u201d\u2019").endswith("?"):
                    held_question = sentence  # may be the last sentence: hold it back
                    continue
                first = False
                spoken.append(sentence)
                if self.timer:
                    self.timer.mark("first_chunk")
                yield sentence
                words += len(sentence.split())
                if words >= max_words:
                    replaced = True  # stopped early: history holds what was said
                    break  # at a sentence end; closing the generators stops generation
        except Exception:  # noqa: BLE001 — a dead model must not kill the call
            log.exception("llm failure")
            msg = "Sorry, I lost my train of thought for a second. Could you say that again?"
            replaced = True
            spoken.append(msg)
            yield msg
        finally:
            sentences.close()  # closes the token stream; llama-server stops generating
        if self.cancelled:
            return
        if held_question:
            replaced = True  # the reply would have ended in a question again: it ends before it
        self._recent_openers.append(opened_with_interjection)
        said = " ".join(spoken).strip()
        self._last_ended_question = said.rstrip("\"')\u201d\u2019").endswith("?")
        model_text = "".join(raw).strip()
        if replaced or self._cancel.is_set() or not model_text:
            reply = " ".join(spoken).strip()
        else:
            reply = f"{prefix} {model_text}".strip() if prefix else model_text
        if reply:
            self.history.append({"role": "assistant", "content": reply})
            if self.cfg.log_transcripts:
                log.info("cellmate: %s", reply)

    def no_speech_prompt(self, strikes: int) -> str:
        if strikes <= 1:
            return "I'm still here. Take your time."
        return "I'll be right here whenever you want to talk. You can hang up any time."

    def transcript(self) -> str:
        who = {"user": "Person", "assistant": self.cfg.persona_name}
        earlier = [f"(Earlier in the call: {self.running_summary})"] if self.running_summary else []
        return "\n".join(earlier + [f"{who[m['role']]}: {m['content']}" for m in self.history])

    def record_call(self) -> bool:
        """Count a completed call before the next pickup, independently of summarization."""
        if not self._call_recorded:
            self._call_recorded = self.memory.record_call(generation=self._memory_generation, character_id=self.character_id)
        return self._call_recorded and self.memory_current

    def end(self) -> None:
        """Hang-up: maybe save a summary, then drop the transcript from RAM."""
        try:
            if not self.record_call():
                return
            said_something = any(m["role"] == "user" for m in self.history)
            if self.memory.mode == "summaries" and said_something and not self.forget:
                raw = self.llm.complete(
                    [{"role": "system", "content": SUMMARY_PROMPT}, {"role": "user", "content": self.transcript()}],
                    max_tokens=200,
                )
                summary, notes = parse_summary(raw)
                if self.safety_mode:
                    summary = (summary + " It was a hard call; resources were shared.").strip()
                self.memory.save_call_summary(summary, notes, self.started, generation=self._memory_generation,
                                              character_id=self.character_id)
        except Exception:  # noqa: BLE001
            log.exception("could not save session summary")
        finally:
            self.history.clear()


_TELLER: JokeTeller | None = None


def _teller() -> JokeTeller:
    """One joke book per process, loaded on first use."""
    global _TELLER
    if _TELLER is None:
        _TELLER = JokeTeller(load_jokes())
    return _TELLER


def _clean_running_summary(raw: str) -> str | None:
    """Two or three sentences for the system prompt; never method talk (same rule as memory)."""
    text = " ".join(clean_for_speech(raw or "").split())[:600].strip()
    if not text:
        return None
    if output_is_unsafe(text) or screen(text).level == Level.METHOD:
        return "A difficult conversation."
    return text


def parse_summary(raw: str) -> tuple[str, list[str]]:
    summary, notes, in_notes = "", [], False
    for line in raw.splitlines():
        line = line.strip()
        if line.upper().startswith("SUMMARY:"):
            summary = line.split(":", 1)[1].strip()
            in_notes = False
        elif line.upper().startswith("NOTES:"):
            in_notes = True
            rest = line.split(":", 1)[1].strip()
            if rest and rest.lower() not in {"none", "-"}:
                notes.append(rest.lstrip("- ").strip())
        elif in_notes and line.startswith("-"):
            n = line.lstrip("- ").strip()
            if n and n.lower() != "none":
                notes.append(n)
        elif not summary and line and not in_notes:
            summary = line  # model ignored the format; keep what it said
    # Belt and braces: never persist method talk even if the model wrote it.
    if output_is_unsafe(summary) or screen(summary).level == Level.METHOD:
        summary = "A difficult conversation."
    notes = [n for n in notes if not output_is_unsafe(n) and screen(n).level < Level.CRISIS]
    return summary, notes[:3]
