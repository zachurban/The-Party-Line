import json
import random
import re
from collections import Counter

import pytest

from cellmate.jokes import (
    CORRECT_LINES,
    DEFAULT_JOKES_PATH,
    GIVE_UP_LINES,
    INVITATIONS,
    RECENT_LIMIT,
    WRONG_LINES,
    Joke,
    JokeBookError,
    JokeTeller,
    answer_reply,
    guess_is_right,
    is_joke_request,
    load_jokes,
    opening,
)

# Words that must never appear in the joke book: profanity, slurs/put-downs, death, illness,
# violence, innuendo, body-shaming. Matched as whole words (with simple plurals).
BANNED = [
    "damn", "hell", "crap", "shit", "fuck", "ass", "bastard", "bitch", "piss", "sexy", "sex", "naked", "kiss",
    "stupid", "idiot", "dumb", "moron", "ugly", "fat", "fatso", "skinny", "chubby", "retard", "crazy", "lunatic",
    "dead", "die", "dies", "died", "dying", "death", "kill", "killed", "killer", "murder", "grave", "graveyard",
    "funeral", "coffin", "ghost", "skeleton", "corpse", "blood", "gun", "guns", "shoot", "shot", "stab", "bomb",
    "war", "sick", "illness", "ill", "disease", "cancer", "hospital", "doctor", "nurse", "medicine", "pill",
    "drunk", "booze", "beer", "whiskey", "wine", "cigarette", "blonde", "wife", "husband", "mother-in-law",
    "girlfriend", "boyfriend"
]
BANNED_RE = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in BANNED) + r")s?\b", re.IGNORECASE)
ALLOWED_PHRASES = ("root beer",)  # "beer" is only allowed as root beer


@pytest.fixture(scope="module")
def jokes():
    return load_jokes()


def _spoken(j: Joke) -> list[str]:
    return [j.question, j.answer] if j.kind == "riddle" else [j.text]


# ---- the data file --------------------------------------------------------

def test_book_loads_with_expected_size_and_mix(jokes):
    assert 140 <= len(jokes) <= 160
    kinds = Counter(j.kind for j in jokes)
    assert set(kinds) == {"pun", "one-liner", "riddle", "observational"}
    assert 0.2 <= kinds["riddle"] / len(jokes) <= 0.3


def test_ids_and_texts_unique(jokes):
    ids = [j.id for j in jokes]
    assert len(ids) == len(set(ids))
    texts = [" ".join(_spoken(j)).lower() for j in jokes]
    assert len(texts) == len(set(texts))
    questions = [j.question.lower() for j in jokes if j.kind == "riddle"]
    assert len(questions) == len(set(questions))


def test_lengths_and_fields(jokes):
    for j in jokes:
        if j.kind == "riddle":
            assert j.question and j.answer and not j.text, j.id
            assert len(j.question.split()) <= 20 and len(j.answer.split()) <= 20, j.id
        else:
            assert j.text and not j.question and not j.answer, j.id
            assert len(j.text.split()) <= 25, j.id


def test_plain_speakable_text(jokes):
    for j in jokes:
        for s in _spoken(j):
            assert s.isascii(), j.id
            assert not re.search(r"[0-9*_#`~<>\[\]()]", s), j.id
            assert not s.lower().startswith("well,"), j.id


def test_no_banned_words(jokes):
    for j in jokes:
        for s in _spoken(j):
            cleaned = s.lower()
            for ok in ALLOWED_PHRASES:
                cleaned = cleaned.replace(ok, "")
            assert not BANNED_RE.search(cleaned), (j.id, BANNED_RE.search(cleaned).group(0))


def test_banned_list_actually_catches():
    assert BANNED_RE.search("the ghost said boo")
    assert BANNED_RE.search("He died laughing")
    assert not BANNED_RE.search("A palm tree")


def test_raw_file_shape():
    for line in DEFAULT_JOKES_PATH.read_text().splitlines():
        d = json.loads(line)
        if d["kind"] == "riddle":
            assert set(d) == {"id", "kind", "question", "answer"}
        else:
            assert set(d) == {"id", "kind", "text"}


# ---- validation -------------------------------------------------------------

def _write(tmp_path, rows):
    p = tmp_path / "jokes.jsonl"
    p.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n")
    return p


GOOD = {"id": "j001", "kind": "pun", "text": "I used to be a banker, but I lost interest."}


@pytest.mark.parametrize("rows, msg", [
    ([GOOD, dict(GOOD, text="Another one entirely.")], "duplicate id"),
    ([GOOD, dict(GOOD, id="j002")], "duplicate joke text"),
    ([{"id": "x1", "kind": "pun", "text": "Hi."}], "id must look like"),
    ([{"id": "j001", "kind": "limerick", "text": "Hi."}], "kind must be"),
    ([{"id": "j001", "kind": "pun"}], "'text' must be"),
    ([{"id": "j001", "kind": "riddle", "question": "What has keys?"}], "'answer' must be"),
    ([{"id": "j001", "kind": "riddle", "text": "Hi.", "question": "Q?", "answer": "A."}], "not 'text'"),
    ([{"id": "j001", "kind": "pun", "text": "Hi.", "answer": "A."}], "only riddles"),
    ([{"id": "j001", "kind": "pun", "text": " ".join(["word"] * 26)}], "limit is 25"),
    ([{"id": "j001", "kind": "riddle", "question": " ".join(["why"] * 21) + "?", "answer": "A."}], "limit is 20"),
    ([{"id": "j001", "kind": "pun", "text": "I have 3 cats."}], "spoken plainly"),
    ([{"id": "j001", "kind": "pun", "text": "A **bold** joke."}], "spoken plainly"),
    ([{"id": "j001", "kind": "pun", "text": "A joke \U0001F600"}], "spoken plainly"),
    (["{not json"], "not valid JSON"),
    ([], "no jokes"),
])
def test_validation_errors(tmp_path, rows, msg):
    with pytest.raises(JokeBookError, match=msg):
        load_jokes(_write(tmp_path, rows))


def test_validation_error_names_the_line(tmp_path):
    with pytest.raises(JokeBookError, match="line 2"):
        load_jokes(_write(tmp_path, [GOOD, dict(GOOD, kind="nope", id="j002")]))


def test_missing_file(tmp_path):
    with pytest.raises(JokeBookError, match="cannot read"):
        load_jokes(tmp_path / "nope.jsonl")


# ---- request detection ------------------------------------------------------

POSITIVE = [
    "Tell me a joke",
    "tell me a joke.",
    "TELL ME A JOKE!",
    "Could you tell me a joke, please?",
    "Tell me another joke",
    "tell us a funny joke",
    "Make me laugh",
    "make me laugh, would you",
    "Got any jokes?",
    "got any good jokes",
    "Do you know any jokes?",
    "do you know any good jokes about cats",
    "Know a good joke?",
    "You know any riddles?",
    "Tell me a riddle",
    "Got a riddle for me?",
    "Give me a riddle",
    "How about a joke?",
    "What about a riddle",
    "I want to hear a joke",
    "I'd like a joke",
    "I need a joke today",
    "I could use a good laugh",
    "Hit me with a joke",
    "Share one of your jokes",
    "Have you got any jokes?",
    "Have you heard any good jokes?",
    "Don't you know any jokes?",
    "Why don't you tell me a joke?",
    "Say something funny",
    "Tell me something funny",
    "Riddle me this",
    "Joke please",
    "A joke?",
    "Jokes!",
    "I don't know. Tell me a joke.",
    "Oh, I'm fine. Got a joke for me?",
    "Tell me your best joke",
    "tell me a corny joke",
    "Hey, tell me a joke",
    "Do you have any jokes",
    "Let me hear a joke",
]

NEGATIVE = [
    "That was no joke",
    "It's no joke, I tell you",
    "You're joking",
    "Are you joking?",
    "My boss is a joke",
    "This job is a joke",
    "Another one of those days",
    "One more thing",
    "One more thing before I go",
    "Another one bites the dust",
    "Is this some kind of joke?",
    "I don't want a joke right now",
    "Don't tell me a joke",
    "Please don't tell me any jokes",
    "No more jokes",
    "No jokes please",
    "Stop telling jokes",
    "Enough with the jokes",
    "Quit joking around",
    "I'm not in the mood",
    "I've got a joke for you",
    "I know a good joke",
    "I heard a funny joke today",
    "Here's a joke for you",
    "Did you hear the one about the farmer",
    "Did you hear the joke about the farmer",
    "The joke's on me",
    "I didn't get the joke",
    "That joke was terrible",
    "He laughed at me",
    "Don't make me laugh",
    "I don't need a laugh",
    "I can't take a joke",
    "I'm telling you, it was awful",
    "I want to talk about my sister",
    "Tell me about the weather",
    "Tell me a story",
    "",
    "   ",
    "...",
]


@pytest.mark.parametrize("text", POSITIVE)
def test_detects_requests(text):
    assert is_joke_request(text)
    assert is_joke_request(text, after_joke=True)


@pytest.mark.parametrize("text", NEGATIVE)
def test_ignores_non_requests(text):
    assert not is_joke_request(text)
    assert not is_joke_request(text, after_joke=True)


FOLLOW_UPS = [
    "Another one",
    "another one!",
    "One more",
    "One more, please",
    "Ha! Good one. Another one!",
    "Haha, tell me another",
    "Tell me another one",
    "Give me another",
    "Another!",
    "More!",
    "Okay, one more",
    "Hit me again",
    "Keep 'em coming",
    "Got another one?",
    "Let's hear another",
    "That was terrible. Tell me a better one.",
]


@pytest.mark.parametrize("text", FOLLOW_UPS)
def test_follow_ups_count_only_after_a_joke(text):
    assert is_joke_request(text, after_joke=True)
    assert not is_joke_request(text, after_joke=False)


@pytest.mark.parametrize("text", [
    "Another one of those days",
    "One more thing",
    "one more time and I'll scream",
    "more or less",
    "I had another one of those headaches",
    "Good one",
    "Ha ha",
    "That's enough, no more",
])
def test_follow_up_lookalikes_never_count(text):
    assert not is_joke_request(text, after_joke=True)


# ---- choosing -----------------------------------------------------------------

def test_no_repeat_within_fifty(jokes):
    teller = JokeTeller(jokes, rng=random.Random(1234))
    told = []
    for _ in range(120):
        j = teller.pick()
        teller.remember(j.id)
        told.append(j.id)
    for i, jid in enumerate(told):
        window = told[max(0, i - RECENT_LIMIT):i]
        assert jid not in window, (i, jid)
    assert len(teller.recent) == RECENT_LIMIT


def test_pick_with_explicit_recent_ids(jokes):
    teller = JokeTeller(jokes, rng=random.Random(7))
    recent = [j.id for j in jokes[:RECENT_LIMIT]]
    for _ in range(200):
        assert teller.pick(recent).id not in recent


def test_only_last_fifty_of_recent_matter():
    js = [Joke(id=f"j{i:03d}", kind="pun", text=f"t{i}") for i in range(1, 53)]
    teller = JokeTeller(js, rng=random.Random(0))
    # j001 and j002 were told long ago (outside the last 50), so they are fresh again.
    recent = [j.id for j in js]
    picks = {teller.pick(recent).id for _ in range(100)}
    assert picks == {"j001", "j002"}


def test_least_recently_told_fallback():
    js = [Joke(id=f"j00{i}", kind="pun", text=f"t{i}") for i in range(1, 4)]
    teller = JokeTeller(js, rng=random.Random(0))
    assert teller.pick(["j002", "j003", "j001"]).id == "j002"
    assert teller.pick(["j002", "j003", "j001", "j002"]).id == "j003"
    # and with the teller's own memory
    for jid in ("j003", "j001", "j002"):
        teller.remember(jid)
    assert teller.pick().id == "j003"


def test_pick_is_uniform_enough(jokes):
    teller = JokeTeller(jokes[:4], rng=random.Random(99))
    counts = Counter(teller.pick([]).id for _ in range(4000))
    assert len(counts) == 4 and min(counts.values()) > 850


def test_remember_caps_and_seeds_from_memory():
    js = [Joke(id=f"j{i:03d}", kind="pun", text=f"t{i}") for i in range(1, 80)]
    teller = JokeTeller(js, recent=[f"j{i:03d}" for i in range(1, 70)])
    assert len(teller.recent) == RECENT_LIMIT and teller.recent[-1] == "j069"
    teller.remember("j070")
    assert len(teller.recent) == RECENT_LIMIT and teller.recent[0] == "j021"


def test_empty_teller_rejected():
    with pytest.raises(ValueError):
        JokeTeller([])


# ---- speaking -------------------------------------------------------------------

PIANO = Joke(id="j001", kind="riddle", question="What has keys but can't open a single lock?", answer="A piano.")
SCARECROW = Joke(id="j002", kind="riddle", question="Why did the scarecrow win an award?",
                 answer="He was outstanding in his field.")
BIKE = Joke(id="j003", kind="riddle", question="Why did the bicycle fall over?", answer="It was two tired.")
PUN = Joke(id="j004", kind="pun", text="I used to be a banker, but I lost interest.")


def test_non_riddle_is_spoken_as_is():
    assert opening(PUN) == PUN.text


def test_riddle_opening_varies_and_invites_a_guess():
    rng = random.Random(3)
    seen = set()
    for _ in range(60):
        s = opening(PIANO, rng)
        assert s.startswith(PIANO.question + " ")
        tail = s[len(PIANO.question) + 1:]
        assert tail in INVITATIONS
        assert not tail.startswith("Well")
        seen.add(tail)
    assert len(seen) >= 3


@pytest.mark.parametrize("guess", ["A piano", "is it a piano?", "Piano!", "the PIANO", "pianos"])
def test_correct_guess(guess):
    reply = answer_reply(PIANO, guess, random.Random(0))
    assert reply.endswith(" A piano.")
    assert reply[: -len(" A piano.")] in CORRECT_LINES


@pytest.mark.parametrize("guess", ["A typewriter", "a door", "hmm, a jail?"])
def test_wrong_guess(guess):
    reply = answer_reply(PIANO, guess, random.Random(0))
    assert reply.endswith(" A piano.")
    assert reply[: -len(" A piano.")] in WRONG_LINES


@pytest.mark.parametrize("guess", ["I give up", "Tell me", "No idea", "I don't know", "Beats me", "dunno",
                                   "What is it?", "You got me", "", "   "])
def test_give_up_just_answers(guess):
    reply = answer_reply(PIANO, guess, random.Random(0))
    assert reply.endswith(" A piano.")
    assert reply[: -len(" A piano.")] in GIVE_UP_LINES


def test_multi_word_answers_are_judged_generously():
    assert guess_is_right(SCARECROW, "because he was outstanding")
    assert guess_is_right(SCARECROW, "he was standing in his field")
    assert not guess_is_right(SCARECROW, "he was tall")
    assert guess_is_right(BIKE, "it was too tired")
    assert not guess_is_right(BIKE, "it was windy")


def test_answer_reply_on_teller_uses_its_rng():
    t = JokeTeller([PIANO, PUN], rng=random.Random(5))
    assert t.answer_reply(PIANO, "a piano").endswith("A piano.")
    assert t.opening(PUN) == PUN.text


def test_every_riddle_accepts_its_own_answer(jokes):
    for j in jokes:
        if j.kind == "riddle":
            assert guess_is_right(j, j.answer), j.id
            assert not guess_is_right(j, "a purple elephant"), j.id
