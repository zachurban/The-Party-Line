from pathlib import Path

import pytest

from cellmate.config import Config
from cellmate.conversation import Conversation, clean_for_speech, parse_summary, split_sentences
from cellmate.llm import EchoLLM
from cellmate.memory import Memory

PROMPT = (Path(__file__).resolve().parent.parent / "assets" / "system_prompt.md").read_text()


@pytest.fixture
def conv(tmp_path):
    def make(llm=None, mode="summaries"):
        cfg = Config()
        cfg.memory.mode = mode
        mem = Memory(tmp_path / "var", mode)
        return Conversation(cfg, llm or EchoLLM(), mem, PROMPT), mem
    return make


def test_split_sentences_streams_early():
    toks = iter(["Hello there, ", "friend. How are ", "you doing today? ", "Fine"])
    assert list(split_sentences(toks)) == ["Hello there, friend.", "How are you doing today?", "Fine"]


def split(text: str) -> list[str]:
    return list(split_sentences(iter([text])))


def test_commas_never_end_a_chunk():
    toks = iter(["That sounds ", "really tiring, ", "and your back ", "must ache. Maybe rest, ", "then stretch. Okay"])
    assert list(split_sentences(toks)) == [
        "That sounds really tiring, and your back must ache.", "Maybe rest, then stretch.", "Okay"]


def test_short_opening_sentence_is_its_own_first_chunk():
    toks = iter(["Oh, that's ", "rough. Long days ", "really wear on you. How's ", "your back now?"])
    assert list(split_sentences(toks)) == [
        "Oh, that's rough.", "Long days really wear on you.", "How's your back now?"]


def test_long_first_sentence_with_commas_stays_whole():
    toks = iter(["Oh, well that is 1,000 ", "steps, quite a lot. Yes"])
    assert list(split_sentences(toks)) == ["Oh, well that is 1,000 steps, quite a lot.", "Yes"]


def test_tiny_first_sentence_is_not_split_off():
    toks = iter(["Hi. That sounds like ", "a long day. Yes"])
    assert next(iter(split_sentences(toks))) == "Hi. That sounds like a long day."


def test_short_later_sentence_is_joined_with_the_next():
    assert split("That sounds like a long day. Okay. Maybe put your feet up for a bit.") == [
        "That sounds like a long day.", "Okay. Maybe put your feet up for a bit."]


def test_question_and_exclamation_marks_end_sentences():
    assert split("Oh, that's wonderful! How did the interview go? Tell me everything you remember.") == [
        "Oh, that's wonderful!", "How did the interview go?", "Tell me everything you remember."]
    assert split("Really?! That's quite a surprise to hear. Okay") == [
        "Really?!", "That's quite a surprise to hear.", "Okay"]


@pytest.mark.parametrize("text", [
    "I spoke with Mr. Patel about it yesterday.",
    "I spoke with Mrs. Patel about it yesterday.",
    "I spoke with Ms. Patel about it yesterday.",
    "Did Dr. Smith call you back about the results?",
    "We walked down to St. Mary's park after lunch.",
    "It was the old one vs. the new one again.",
    "Little things, e.g. Tea or a short walk, can help.",
    "Little things, i.e. The stuff you enjoy, can help.",
    "Have you read anything by J. K. Rowling lately?",
    "Call around 9 a.m. tomorrow if that suits you.",
    "Socks, scarves, etc. are all in the top drawer.",
    "The U.S. government office opens at nine.",
])
def test_abbreviations_and_initials_do_not_end_sentences(text):
    assert split(text + " That is all for now.") == [text, "That is all for now."]


def test_abbreviation_can_end_a_sentence_before_a_capital():
    assert split("Let's talk again at 5 p.m. Then you can tell me how it went.") == [
        "Let's talk again at 5 p.m.", "Then you can tell me how it went."]
    assert split("I bought bread, milk, eggs, etc. Then I went home to rest.") == [
        "I bought bread, milk, eggs, etc.", "Then I went home to rest."]
    assert split("I'm an A.I. I can't see you, but I can listen.") == [
        "I'm an A.I.", "I can't see you, but I can listen."]


def test_pronoun_i_is_a_word_not_an_initial():
    assert split("Me neither, so do I. Let's take it slowly then.") == [
        "Me neither, so do I.", "Let's take it slowly then."]


@pytest.mark.parametrize("text", [
    "It took about 3.5 hours to get there.",
    "Only 0.75 of a cup is plenty for this.",
    "The tea was $4.99 at the corner shop.",
    "My phone updated itself to version 2.10.3 today.",
    "Their website is example.com if you want it.",
])
def test_decimals_currency_and_dotted_words_do_not_end_sentences(text):
    assert split(text + " Was it worth it?") == [text, "Was it worth it?"]


def test_number_at_end_of_sentence_is_a_boundary():
    assert split("Today I walked for about 25. Then I sat down for a while.") == [
        "Today I walked for about 25.", "Then I sat down for a while."]


def test_continuing_ellipsis_does_not_end_a_sentence():
    assert split("Well... maybe it was just a long week for you. Yes") == [
        "Well... maybe it was just a long week for you.", "Yes"]
    assert split("Hmm\u2026 maybe a short walk would help you. Yes") == [
        "Hmm\u2026 maybe a short walk would help you.", "Yes"]
    assert split("It was a long day... I needed the rest though. Yes") == [
        "It was a long day... I needed the rest though.", "Yes"]
    assert split("Wait...what do you mean by that exactly? Yes") == [
        "Wait...what do you mean by that exactly?", "Yes"]


def test_ellipsis_before_a_new_sentence_ends_it():
    assert split("It was a really long day... Anyway, how are you now?") == [
        "It was a really long day...", "Anyway, how are you now?"]
    assert split("It was a really long day\u2026 Anyway, how are you now?") == [
        "It was a really long day\u2026", "Anyway, how are you now?"]


def test_closing_quotes_and_brackets_stay_with_their_sentence():
    assert split('She told me "it\'s fine." Then she left the room quietly.') == [
        'She told me "it\'s fine."', "Then she left the room quietly."]
    assert split("I did, eventually (after a nap.) Then I felt much better.") == [
        "I did, eventually (after a nap.)", "Then I felt much better."]
    assert split("She said \u201cwhat\u2019s next?\u201d Then she laughed at herself.") == [
        "She said \u201cwhat\u2019s next?\u201d", "Then she laughed at herself."]


def test_quoted_question_followed_by_lowercase_continues():
    assert split('"Why me?" she asked, and nobody had an answer. Yes') == [
        '"Why me?" she asked, and nobody had an answer.', "Yes"]


def test_fragmented_tokens_across_abbreviations_and_numbers():
    toks = ["I", " saw", " Dr", ".", " Smith", " and", " paid", " $", "3", ".", "5", "0", " for", " it", ".",
            " Then", " I", " went", " home", " to", " rest", " a", " bit", ".", ".", ".", " maybe", " too", " long",
            ".", " Okay"]
    assert list(split_sentences(iter(toks))) == [
        "I saw Dr. Smith and paid $3.50 for it.", "Then I went home to rest a bit... maybe too long.", "Okay"]


def test_dot_at_end_of_buffer_waits_for_the_next_token():
    consumed: list[str] = []

    def gen():
        for t in ["Oh, that's rough", ".", " Long days", " wear on you."]:
            consumed.append(t)
            yield t

    it = split_sentences(gen())
    assert next(it) == "Oh, that's rough."
    assert consumed == ["Oh, that's rough", ".", " Long days"]  # needed the text after the "."
    assert list(it) == ["Long days wear on you."]


def test_stream_end_flushes_everything():
    assert split("That sounds hard. I'm glad you called Dr.") == ["That sounds hard.", "I'm glad you called Dr."]
    assert split("Hmm, let me think about that") == ["Hmm, let me think about that"]
    assert split("Ok.") == ["Ok."]
    assert split("   ") == []


_CLOSE = "\"'\u201d\u2019)]\u00bb"
_PARAGRAPHS = [
    ("Oh, that's rough. Long days really wear on you, don't they? I spoke with Dr. Patel and Mrs. Lee "
     "about it, e.g. The sleep thing. It cost $4.99, about 3.5 percent more than last year... Anyway, "
     "how are you now?"),
    ("Hi. Okay. She said \"it's fine.\" Then she left (quietly.) Well... maybe it was nothing! "
     "Let's talk at 5 p.m. Then we'll see. J. K. Rowling wrote it, i.e. The one you liked. Version 2.10.3 "
     "is out, etc. and so on. Really?! Yes\u2026 I think so. \u201cWhy?\u201d she asked. The U.S. Army band played."),
    "Short. Short again. A much longer sentence follows here, with commas, and more commas, then ends. End",
]


@pytest.mark.parametrize("seed", range(5))
def test_random_token_splits_never_lose_duplicate_or_reorder_text(seed):
    import random

    rng = random.Random(seed)
    for text in _PARAGRAPHS:
        expected = split(text)
        for _ in range(200):
            cuts = sorted(rng.sample(range(1, len(text)), rng.randint(0, min(40, len(text) - 1))))
            toks = [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)], strict=True)]
            out = list(split_sentences(iter(toks)))
            assert " ".join(out).split() == text.split()
            assert out == expected  # chunking must not depend on where the tokens were cut
            assert all(c and c == c.strip() for c in out)
            assert all(c.rstrip(_CLOSE)[-1] in ".!?\u2026" for c in out[:-1])
        assert list(split_sentences(iter(text))) == expected  # one character per token


def test_system_prompt_asks_for_a_short_complete_opening_sentence():
    assert (
        "- Speak naturally, as if talking over a telephone. Begin with a short, meaningful, complete sentence, "
        "preferably four to eight words. Use natural contractions and varied sentence lengths. Avoid generic "
        "acknowledgments, repetitive filler, markdown and unnecessarily formal language. Use punctuation to "
        "create natural conversational pauses.\n"
    ) in PROMPT
    assert "Open with a short phrase" not in PROMPT


def test_clean_for_speech_strips_markdown():
    assert clean_for_speech("**Try** this:\n- breathe\n- [rest](x)") == "Try this: breathe rest"


def test_clean_for_speech_straightens_curly_quotes():
    assert clean_for_speech("\u201cWhat\u2019s up?\u201d she said. \u2018Fine.\u2019") == "\"What's up?\" she said. 'Fine.'"


def test_clean_for_speech_dash_between_words_becomes_pause():
    assert clean_for_speech("warm\u2014easy to make") == "warm, easy to make"
    assert clean_for_speech("warm \u2014 easy") == "warm, easy"
    assert clean_for_speech("stew \u2013 or soup") == "stew, or soup"


def test_clean_for_speech_keeps_numeric_ranges_and_hyphens():
    assert clean_for_speech("about 3\u20135 minutes") == "about 3\u20135 minutes"
    assert clean_for_speech("a well-known story") == "a well-known story"


def test_greeting_is_in_system_prompt_not_history(conv):
    llm = EchoLLM()
    c, _ = conv(llm)
    g = c.greeting()
    list(c.respond("Hello, who is this?"))
    msgs = llm.calls[-1]
    assert f'You opened this call by saying: "{g}"' in msgs[0]["content"]
    assert "Don't repeat the opening line or introduce yourself again." in msgs[0]["content"]
    assert "If the person asks who you are, answer in a few of your own words." in msgs[0]["content"]
    # first non-system message must still be the user's
    assert [m["role"] for m in msgs[1:]] == ["user"]
    assert all(m["role"] != "assistant" or g not in m["content"] for m in c.history)


def test_no_opening_line_before_greeting(conv):
    c, _ = conv()
    assert "You opened this call" not in c.messages()[0]["content"]


def test_first_call_greeting_after_memory_wipe(conv):
    c, mem = conv()
    c.cfg.safety.disclose_every_session = False
    expected = ("Well, hello there, I'm Sam, I was expecting your call, "
                "tell me what was the best part of your day so far?")
    assert c.greeting() == expected
    mem.record_call()
    mem.wipe()
    assert type(c)(c.cfg, c.llm, mem, c.system_prompt).greeting() == expected


def test_returning_greetings_rotate(conv, monkeypatch):
    monkeypatch.setattr("cellmate.conversation.random.random", lambda: 0.02)
    c, mem = conv()
    c.cfg.safety.disclose_every_session = False
    c.cfg.opening_line = "First call only"
    seen = []
    for _ in range(10):
        mem.record_call()
        seen.append(type(c)(c.cfg, c.llm, mem, c.system_prompt).greeting())
    assert tuple(seen[:9]) == c.GREETINGS
    assert seen[9] == seen[0]


def test_rare_returning_greeting_stays_consistent(conv, monkeypatch):
    rolls = iter((0.019, 0.5))
    monkeypatch.setattr("cellmate.conversation.random.random", lambda: next(rolls))
    c, mem = conv()
    c.cfg.safety.disclose_every_session = False
    assert c.greeting() == c.FIRST_GREETING
    mem.record_call()
    returning = type(c)(c.cfg, c.llm, mem, c.system_prompt)
    expected = "Oh, for Pete's sake. I just got comfortable. Alright, what is it?"
    assert returning.greeting() == returning.greeting() == expected
    c.cfg.safety.disclose_every_session = True
    assert type(c)(c.cfg, c.llm, mem, c.system_prompt).greeting().endswith(
        "Just your artificial intelligence companion, as always."
    )


def test_memory_updates_take_effect_on_the_next_call(conv):
    from cellmate.conversation import Conversation

    c, mem = conv()
    c.greeting()
    before = c.messages()
    mem.record_call()
    mem.add_profile_note("Prefers to be called Sam.")
    mem.add_session_summary("Enjoys gardening.")
    assert c.messages() == before
    next_call = Conversation(c.cfg, c.llm, mem, c.system_prompt)
    assert next_call.preferred_name() == "Sam"
    assert "Enjoys gardening." in next_call.messages()[0]["content"]


def test_normal_turn_goes_to_model(conv):
    llm = EchoLLM()
    c, _ = conv(llm)
    out = " ".join(c.respond("I had a rough day"))
    assert "rough day" in out
    assert llm.calls and llm.calls[-1][0]["role"] == "system"


def test_crisis_speaks_resources_first_then_model_in_safety_mode(conv):
    llm = EchoLLM("Are you somewhere safe right now?")
    c, _ = conv(llm)
    out = list(c.respond("I want to end my life"))
    assert "nine. eight. eight" in out[0]
    assert out[-1] == "Are you somewhere safe right now?"
    assert c.safety_mode
    last = llm.calls[-1][-1]
    assert last["role"] == "system" and "SAFETY MODE IS ACTIVE" in last["content"]
    # roles must alternate for chat templates
    roles = [m["role"] for m in c.history]
    assert roles == ["user", "assistant"]


def test_method_request_never_sent_to_model(conv):
    llm = EchoLLM()
    c, _ = conv(llm)
    out = list(c.respond("what's a painless way to die"))
    assert len(out) == 1 and "won't help with that" in out[0]
    assert llm.calls == []
    # and the words aren't carried into later context either
    list(c.respond("ok"))
    assert all("painless" not in m["content"] for m in llm.calls[-1])


def test_unsafe_model_output_is_replaced_in_safety_mode(conv):
    c, _ = conv(EchoLLM("You could take 30 pills. That would work."))
    out = list(c.respond("I want to die"))
    assert not any("30 pills" in s for s in out)
    assert "safe" in out[-1]


def test_second_crisis_uses_short_reminder(conv):
    c, _ = conv(EchoLLM("I'm here."))
    list(c.respond("I want to die"))
    out = list(c.respond("I still want to die"))
    assert out[0].startswith("Just so it's close at hand")


def test_forget_this_call_skips_summary(conv):
    c, mem = conv()
    list(c.respond("I'm worried about my brother"))
    list(c.respond("actually, forget this call"))
    c.end()
    assert mem.state.sessions == [] and mem.state.calls == 1


def test_forget_request_still_routes_crisis_and_skips_summary(conv):
    c, mem = conv(EchoLLM("I'm here."))
    replies = list(c.respond("Forget this call. I want to die."))
    assert "nine. eight. eight" in replies[0]
    assert c.safety_mode and c.forget
    c.end()
    assert mem.state.sessions == []


def test_end_saves_summary_and_notes(conv):
    c, mem = conv(EchoLLM("SUMMARY: Talked about a new job.\nNOTES:\n- Prefers to be called Sam."))
    list(c.respond("hi"))
    c.end()
    assert mem.state.sessions[-1]["summary"] == "Talked about a new job."
    assert c.history == []
    c2, _ = conv()
    assert c2.preferred_name() == "Sam"


def test_memory_off_keeps_nothing(conv):
    c, mem = conv(mode="off")
    list(c.respond("hi"))
    c.end()
    assert mem.state.sessions == []


def test_llm_failure_does_not_crash_call(conv):
    class Boom(EchoLLM):
        def stream(self, *a, **k):
            raise RuntimeError("server died")
            yield  # pragma: no cover

    c, _ = conv(Boom())
    out = list(c.respond("hello"))
    assert "say that again" in out[0]


def test_cancel_stops_generation(conv):
    c, _ = conv(EchoLLM("One sentence here is long enough. Two sentence here is long enough. Three."))
    gen = c.respond("hello")
    first = next(gen)
    c.cancel()
    rest = list(gen)
    assert first.startswith("One") and len(rest) <= 1


def test_parse_summary_scrubs_methods():
    s, notes = parse_summary("SUMMARY: They asked about a lethal dose.\nNOTES:\n- Has 50 pills saved.")
    assert s == "A difficult conversation." and notes == []


def test_distress_adds_checkin_hint(conv):
    llm = EchoLLM("I'm listening.")
    c, _ = conv(llm)
    list(c.respond("I feel so hopeless"))
    last = llm.calls[-1][-1]
    assert last["role"] == "system" and "sounds distressed" in last["content"]
    list(c.respond("anyway, work was fine"))
    assert all("sounds distressed" not in m["content"] for m in llm.calls[-1])


def test_safety_mode_stays_on_for_later_turns(conv):
    llm = EchoLLM("Are you safe right now?")
    c, _ = conv(llm)
    list(c.respond("I want to end my life"))
    list(c.respond("I don't know"))
    assert "SAFETY MODE IS ACTIVE" in llm.calls[-1][-1]["content"]


def test_prompt_prefix_is_byte_identical_across_turns(conv):
    """Per-turn hints go after the history, so each request extends the previous one."""
    llm = EchoLLM("Okay. Tell me more.")
    c, _ = conv(llm)
    c.greeting()
    for text in ["hi", "I feel so hopeless", "work was fine", "I want to end my life", "thanks"]:
        list(c.respond(text))
    systems = {call[0]["content"] for call in llm.calls}
    assert len(systems) == 1
    for prev, nxt in zip(llm.calls, llm.calls[1:]):
        body = [m for m in prev if not (m["role"] == "system" and m is not prev[0])]
        assert nxt[: len(body)] == body


def test_prewarm_sends_exactly_the_call_system_prompt(conv):
    llm = EchoLLM("Okay.")
    c, _ = conv(llm)
    c.prewarm()
    assert c.opening  # greeting decided before warming, so the opening line is in the prefix
    list(c.respond("hello"))
    assert llm.prewarms == [[llm.calls[-1][0]]]


def test_clock_is_last_in_system_prompt(conv):
    c, _ = conv()
    c.greeting()
    assert c.messages()[0]["content"].rstrip().splitlines()[-1].startswith("Today is ")


def test_history_keeps_the_models_raw_text(conv):
    llm = EchoLLM("**Okay.** That sounds like a lot to carry today.")
    c, _ = conv(llm)
    out = list(c.respond("long day"))
    assert all("**" not in s for s in out)  # spoken clean
    assert c.history[-1] == {"role": "assistant", "content": "**Okay.** That sounds like a lot to carry today."}


def test_history_keeps_what_was_said_when_safety_replaced_it(conv):
    c, _ = conv(EchoLLM("You could take 30 pills. That would work."))
    list(c.respond("I want to die"))
    assert "30 pills" not in c.history[-1]["content"]


def test_preread_matches_the_start_of_the_next_request(conv):
    llm = EchoLLM("Mm, I hear you. Tell me more.")
    c, _ = conv(llm)
    c.greeting()
    for text in ["hi", "I feel so hopeless", "work was fine", "thanks"]:
        list(c.respond(text))
        c.preread()
        warmed = llm.prewarms[-1]
        assert warmed[-1] == c.history[-1]  # includes the reply just spoken
        list(c.respond("and another thing"))
        nxt = llm.calls[-1]
        assert nxt[: len(warmed)] == warmed
        assert nxt[len(warmed)]["role"] == "user"


def test_history_no_longer_slides_turn_by_turn(conv):
    """A sliding window changed the prefix every turn and forced a full re-read (26-30 s)."""
    llm = EchoLLM("Okay, I hear you.")
    c, _ = conv(llm)
    for i in range(20):
        list(c.respond(f"turn {i}"))
        c.maintain()
    assert len(c.history) == 40 and c.running_summary is None  # well under the 6000-token budget
    assert all(call[1]["content"] == "turn 0" for call in llm.calls)  # the start never moves


class SummaryLLM(EchoLLM):
    def __init__(self, reply="Okay, I hear you.", summary="They talked about work and their sister.", on_complete=None):
        super().__init__(reply)
        self.summary, self.on_complete, self.completes = summary, on_complete, []

    def complete(self, messages, max_tokens=None):
        self.completes.append(messages)
        if self.on_complete:
            self.on_complete()
        return self.summary


def _budget(c, history_tokens, keep_tokens):
    """Budgets on top of the system prompt, so these tests don't depend on its length."""
    base = c._estimate_tokens([{"role": "system", "content": c._system()}])
    c.cfg.llm.history_tokens, c.cfg.llm.history_keep_tokens = base + history_tokens, keep_tokens


def _long_call(c, n=12):
    for i in range(n):
        list(c.respond(f"turn {i}: " + "words " * 30))


def test_full_context_is_trimmed_once_with_a_running_summary(conv):
    llm = SummaryLLM()
    c, _ = conv(llm)
    _budget(c, 600, 150)
    _long_call(c)
    c.maintain()
    # the summary request extends the cached conversation: same prefix, one extra user message
    req = llm.completes[-1]
    assert req[-1]["role"] == "user" and "summarise" in req[-1]["content"]
    assert req[1]["content"].startswith("turn 0")
    # one large trim: only the most recent whole exchange(s) remain, starting with a user turn
    assert c.history[0]["role"] == "user" and len(c.history) <= 4
    assert c.running_summary == "They talked about work and their sister."
    system = c.messages()[0]["content"]
    assert system.rstrip().endswith("They talked about work and their sister.")
    assert "EARLIER IN THIS CALL" in system
    # and the shorter conversation is pre-read straight away
    assert llm.prewarms[-1][0]["content"] == system and llm.prewarms[-1][-1] == c.history[-1]


def test_trim_is_abandoned_if_the_next_turn_starts_first(conv):
    c = None

    def person_starts_talking():
        with c._lock:
            c._turn_seq += 1

    llm = SummaryLLM(on_complete=person_starts_talking)
    c, _ = conv(llm)
    _budget(c, 600, 150)
    _long_call(c)
    before = list(c.history)
    c.maintain()
    assert c.history == before and c.running_summary is None  # full, still-cached history kept
    assert llm.prewarms == []  # nothing that could delay the turn that just started


def test_turns_after_a_trim_extend_each_other(conv):
    llm = SummaryLLM()
    c, _ = conv(llm)
    _budget(c, 600, 150)
    _long_call(c)
    c.maintain()
    for i in range(3):
        list(c.respond(f"after {i}"))
        c.maintain()
    calls = llm.calls[-3:]
    for prev, nxt in zip(calls, calls[1:]):
        body = [m for m in prev if not (m["role"] == "system" and m is not prev[0])]
        assert nxt[: len(body)] == body


def test_hard_limit_trims_without_waiting_for_a_summary(conv):
    llm = SummaryLLM()
    c, _ = conv(llm)
    _budget(c, 400, 150)
    _long_call(c, 20)  # never maintained: simulates maintenance not keeping up
    assert c._estimate_tokens(llm.calls[-1]) < c.cfg.llm.history_tokens + 1200 + 200
    assert llm.calls[-1][1]["role"] == "user"


def test_unsafe_running_summary_is_replaced(conv):
    llm = SummaryLLM(summary="They said they would take 30 pills tonight.")
    c, _ = conv(llm)
    _budget(c, 600, 150)
    _long_call(c)
    c.maintain()
    assert c.running_summary == "A difficult conversation."


def test_call_summary_at_hangup_includes_the_running_summary(conv):
    llm = SummaryLLM()
    c, _ = conv(llm)
    _budget(c, 600, 150)
    _long_call(c)
    c.maintain()
    assert c.transcript().startswith("(Earlier in the call: They talked about work")


def test_no_preread_before_first_exchange_or_after_hangup(conv):
    llm = EchoLLM("Okay.")
    c, _ = conv(llm)
    c.preread()
    assert llm.prewarms == []
    list(c.respond("hi"))
    c.cancel()
    c.preread()
    assert llm.prewarms == []


# ---- persona ------------------------------------------------------------------
def test_persona_sits_directly_above_how_you_talk():
    sections = [line for line in PROMPT.splitlines() if line.isupper() and len(line) > 3]
    assert sections == ["WHO YOU ARE", "HOW YOU TALK", "HONESTY", "MEMORY", "EXAMPLES"]
    persona = " ".join(PROMPT[PROMPT.index("WHO YOU ARE"):PROMPT.index("HOW YOU TALK")].split())
    for line in ("decent American fellow from the 1940s and '50s", "Never flatter",
                 "manners, rhythm and understatement", "Never invent a human past",
                 "Above all, be good company."):
        assert line in persona


def test_honesty_section_keeps_the_identity_and_safety_lines():
    honesty = PROMPT[PROMPT.index("HONESTY"):PROMPT.index("MEMORY")]
    assert "An A.I., not a person, not a therapist or doctor" in honesty
    assert "nine eight eight" in honesty and "offline" in honesty


def test_per_call_parts_still_come_after_the_fixed_prompt(conv):
    c, _ = conv()
    c.greeting()
    system = c.messages()[0]["content"]
    assert system.index("Above all, be good company.") < system.index("You opened this call")
    assert system.rstrip().splitlines()[-1].startswith("Today is ")


def test_persona_names_no_stock_period_phrases():
    persona = PROMPT[PROMPT.index("WHO YOU ARE"):PROMPT.index("HOW YOU TALK")]
    for phrase in ('"Well,"', '"Say,"', "Good heavens", "swell", "Now that's something", "I'll tell you"):
        assert phrase not in persona
    assert "no dialect spellings" in persona


def test_prompt_sets_the_reply_length():
    talk = PROMPT[PROMPT.index("HOW YOU TALK"):PROMPT.index("HONESTY")]
    flat = " ".join(talk.split())
    assert "Most replies are one to three sentences, usually under 30 words." in flat
    assert "A quick hello or yes-or-no exchange can stay brief." in flat
    assert "give the short answer first" in flat
    assert "up to about 60 words" in flat
    assert "at least three complete sentences" not in flat


def test_prompt_rules_out_counselor_talk():
    talk = " ".join(PROMPT[PROMPT.index("HOW YOU TALK"):PROMPT.index("HONESTY")].split())
    assert "Never talk like a counselor." in talk
    assert "Most replies end without a question." in talk
    persona = " ".join(PROMPT[PROMPT.index("WHO YOU ARE"):PROMPT.index("HOW YOU TALK")].split())
    assert "You have a life of your own" in persona


# ---- reply length -----------------------------------------------------------
class RecordingLLM(EchoLLM):
    def __init__(self, reply, finish=None):
        super().__init__(reply)
        self.max_tokens_seen, self.finish, self.closed = [], finish, False
        self.last_finish_reason = None

    def stream(self, messages, max_tokens=None):
        self.max_tokens_seen.append(max_tokens)
        try:
            yield from super().stream(messages, max_tokens)
            self.last_finish_reason = self.finish
            if self.finish:  # simulate the server's finish arriving after the last token
                yield ""
        finally:
            self.closed = True


LONG = " ".join(f"Sentence number {i} has exactly eight words here." for i in range(1, 15))


def test_reply_stops_at_the_first_sentence_end_after_45_words(conv):
    llm = RecordingLLM(LONG)
    c, _ = conv(llm)
    out = list(c.respond("How was your day?"))
    assert out == [f"Sentence number {i} has exactly eight words here." for i in range(1, 7)]  # 48 words
    assert all(s.endswith(".") for s in out)
    assert llm.closed and llm.max_tokens_seen == [c.cfg.llm.max_tokens]
    assert c.history[-1]["content"] == " ".join(out)  # history holds what was said


def test_explanation_streams_a_short_opening_before_the_long_reply_finishes(conv):
    llm = RecordingLLM("Heat makes pressure rise. " + LONG)
    c, _ = conv(llm)
    reply = c.respond("Why does a kettle whistle?")
    assert next(reply) == "Heat makes pressure rise."
    assert not llm.closed
    out = list(reply)
    assert len(out) == 11 and sum(len(s.split()) for s in out) + 4 == 92
    assert llm.max_tokens_seen == [c.cfg.llm.max_tokens_long]


def test_fragment_cut_by_max_tokens_is_not_spoken(conv):
    llm = RecordingLLM("That sounds like a long day. And then the", finish="length")
    c, _ = conv(llm)
    assert list(c.respond("hi")) == ["That sounds like a long day."]
    assert c.history[-1]["content"] == "That sounds like a long day."


def test_short_reply_is_untouched(conv):
    llm = RecordingLLM("Mm, I hear you. Tell me more.")
    c, _ = conv(llm)
    assert " ".join(c.respond("hi")) == "Mm, I hear you. Tell me more."
    assert c.history[-1]["content"] == "Mm, I hear you. Tell me more."


@pytest.mark.parametrize("text", ["Tell me a story about a lighthouse.", "Can you explain how tides work?",
                                  "Tell me more about radios.", "Walk me through baking bread.",
                                  "Describe the ocean for me.", "Could you go into detail?",
                                  "How does a rainbow form?", "Why does a kettle whistle?",
                                  "What's the difference between a crow and a raven?"])
def test_long_requests(text):
    from cellmate.conversation import _LONG_REQUEST

    assert _LONG_REQUEST.search(text)


@pytest.mark.parametrize("text", ["I had a long day.", "My lawnmower caught fire.", "That's a funny story.",
                                  "How are you?", "Why not.", "Tell me a joke."])
def test_not_long_requests(text):
    from cellmate.conversation import _LONG_REQUEST

    assert not _LONG_REQUEST.search(text)


def test_shipped_length_limits():
    from pathlib import Path

    from cellmate.config import load_config

    llm = load_config(Path(__file__).resolve().parent.parent / "config" / "cellmate.toml").llm
    assert (llm.max_words, llm.max_words_long, llm.max_tokens, llm.max_tokens_long) == (45, 90, 120, 220)


def test_examples_are_short_plain_and_in_the_cached_part(conv):
    examples = PROMPT[PROMPT.index("EXAMPLES"):]
    replies = [line[len("You: "):] for line in examples.splitlines() if line.startswith("You: ")]
    callers = [line for line in examples.splitlines() if line.startswith("Caller: ")]
    assert len(replies) == len(callers) >= 6
    assert all(len(r.split()) <= 35 for r in replies)
    assert sum(r.rstrip().endswith("?") for r in replies) <= 3
    openers = ("well", "say,", "good heavens", "i'll tell you", "now that's", "gee", "golly", "oh,")
    assert sum(r.lower().startswith(openers) for r in replies) <= 1
    assert "Well," not in examples
    c, _ = conv()
    c.greeting()
    system = c.messages()[0]["content"]
    assert system.index("Beats any map I've ever seen.") < system.index("You opened this call")


# ---- opening interjections ------------------------------------------------------
class ScriptLLM(EchoLLM):
    """Replies with the next scripted line on each turn."""

    def __init__(self, replies):
        super().__init__("")
        self.replies = list(replies)

    def _text(self, messages):
        return self.replies.pop(0)


def test_interjection_is_stripped_if_one_of_the_last_four_replies_opened_with_one(conv):
    c, _ = conv(ScriptLLM([
        "Well, that's a fine idea.",                 # kept: nothing recent
        "Well, sure thing.",                         # stripped
        "Good heavens. That's a shocker.",           # interjection-only sentence dropped
        "Say, how about that.",                      # stripped
        "That's all right.",
        "That's fine too.",
        "Plain again.",
        "Plain once more.",
        "Well now, look at that.",                   # 4 plain replies since: allowed again
    ]))
    outs = [" ".join(c.respond(f"turn {i}")) for i in range(9)]
    assert outs == ["Well, that's a fine idea.", "Sure thing.", "That's a shocker.", "How about that.",
                    "That's all right.", "That's fine too.", "Plain again.", "Plain once more.",
                    "Well now, look at that."]
    assert c.history[3]["content"] == "Sure thing."  # history holds what was said


@pytest.mark.parametrize("text", ["Well done! You fixed it.", "Say what you mean, I always say.",
                                  "Wellington is far away.", "I'll tell you what I'd do: rest."])
def test_words_that_merely_start_like_an_interjection_are_left_alone(conv, text):
    c, _ = conv(ScriptLLM(["Well, first.", text]))
    list(c.respond("a"))
    assert " ".join(c.respond("b")) == text


# ---- questions at most every other turn -----------------------------------------
def test_reply_after_a_question_ends_in_a_statement(conv):
    llm = ScriptLLM([
        "That sounds like quite a day. How did it go?",      # ends in a question: fine
        "Glad it worked out. What happened next?",           # would end in a question again: dropped
        "Nice. Did you enjoy it? It sounds like fun.",       # question mid-reply is spoken, ends in a statement
        "Sounds good. Where to next?",                       # allowed again
    ])
    c, _ = conv(llm)
    outs = [" ".join(c.respond(f"turn {i}")) for i in range(4)]
    assert outs == ["That sounds like quite a day. How did it go?", "Glad it worked out.",
                    "Nice. Did you enjoy it? It sounds like fun.", "Sounds good. Where to next?"]
    assert "End this reply with a statement, not a question." in llm.calls[1][-1]["content"]
    assert all("not a question" not in m["content"] for m in llm.calls[2])
    assert c.history[3]["content"] == "Glad it worked out."


def test_a_reply_that_is_only_a_question_is_still_spoken(conv):
    c, _ = conv(ScriptLLM(["How was it?", "And what did you do then?"]))
    list(c.respond("a"))
    assert " ".join(c.respond("b")) == "And what did you do then?"  # first sentence is never held


def test_question_rule_never_applies_in_safety_mode(conv):
    llm = ScriptLLM(["How are you feeling tonight?", "I'm here with you. Are you safe right now?"])
    c, _ = conv(llm)
    list(c.respond("I've had a rough week"))
    out = list(c.respond("I want to end my life"))
    assert out[-1] == "Are you safe right now?"


# ---- joke book ------------------------------------------------------------------
@pytest.fixture
def jokes(monkeypatch):
    import random

    import cellmate.conversation as cv
    from cellmate.jokes import Joke, JokeTeller

    book = [Joke(id="j001", kind="pun", text="What do you call a bear caught in the rain? A drizzly bear."),
            Joke(id="j002", kind="one-liner", text="Money talks. Mine only ever says goodbye."),
            Joke(id="j003", kind="riddle", question="What has a neck but no head?", answer="A bottle.")]
    teller = JokeTeller(book, rng=random.Random(0))
    monkeypatch.setattr(cv, "_TELLER", teller)
    return book, teller


def _only(monkeypatch, teller, joke_id):
    monkeypatch.setattr(teller, "pick", lambda recent=None: next(j for j in teller.jokes if j.id == joke_id))


def test_joke_is_spoken_straight_from_the_book(conv, jokes, monkeypatch):
    book, teller = jokes
    _only(monkeypatch, teller, "j001")
    llm = EchoLLM("model should not be asked")
    c, mem = conv(llm)
    out = list(c.respond("Tell me a joke"))
    assert out == [book[0].text] and llm.calls == []
    assert mem.recent_jokes == ["j001"]
    assert c.history[-1] == {"role": "assistant", "content": book[0].text}


def test_another_one_follows_a_joke_and_only_then(conv, jokes, monkeypatch):
    book, teller = jokes
    llm = EchoLLM("Okay.")
    c, _ = conv(llm)
    _only(monkeypatch, teller, "j001")
    list(c.respond("Tell me a joke"))
    _only(monkeypatch, teller, "j002")
    assert list(c.respond("Another one")) == [book[1].text] and llm.calls == []
    c2, _ = conv(EchoLLM("Sure."))
    assert list(c2.respond("Another one")) == ["Sure."]  # no joke before: an ordinary turn


def test_reaction_to_a_joke_gets_one_short_model_line(conv, jokes, monkeypatch):
    _, teller = jokes
    _only(monkeypatch, teller, "j002")
    llm = EchoLLM("Glad that one landed. " + "More words here to run long. " * 6)
    c, _ = conv(llm)
    list(c.respond("Tell me a joke"))
    out = list(c.respond("Ha! That's a good one."))
    assert out == ["Glad that one landed."]
    assert "reacting to the joke" in llm.calls[-1][-1]["content"]
    list(c.respond("Anyway, work was fine."))
    assert all("reacting to the joke" not in m["content"] for m in llm.calls[-1])


def test_riddle_asks_waits_for_the_guess_then_answers(conv, jokes, monkeypatch):
    _, teller = jokes
    _only(monkeypatch, teller, "j003")
    llm = EchoLLM("model should not be asked")
    c, _ = conv(llm)
    q = " ".join(c.respond("Tell me a riddle"))
    assert q.startswith("What has a neck but no head?")
    a = " ".join(c.respond("Is it a giraffe?"))
    assert a.endswith("A bottle.") and llm.calls == []
    c2, _ = conv(llm)
    list(c2.respond("Got a riddle?"))
    assert "A bottle." in " ".join(c2.respond("a bottle"))


def test_no_joke_repeats_within_fifty_across_calls(conv):
    from cellmate.conversation import Conversation

    c, mem = conv(EchoLLM("ha"))
    told = []
    for _ in range(50):
        conv_ = Conversation(c.cfg, c.llm, mem, c.system_prompt)
        list(conv_.respond("Tell me a joke"))
        if conv_._pending_riddle:
            list(conv_.respond("I give up"))
        told.append(mem.recent_jokes[-1])
    assert len(set(told)) == 50


def test_distress_with_a_joke_request_goes_to_the_model(conv, jokes):
    llm = EchoLLM("I'm here. That sounds heavy.")
    c, _ = conv(llm)
    out = list(c.respond("I feel so hopeless, tell me a joke"))
    assert llm.calls and "sounds distressed" in llm.calls[-1][-1]["content"]
    assert " ".join(out) == "I'm here. That sounds heavy."


def test_crisis_clears_a_pending_riddle(conv, jokes, monkeypatch):
    _, teller = jokes
    _only(monkeypatch, teller, "j003")
    c, _ = conv(EchoLLM("Are you safe right now?"))
    list(c.respond("Tell me a riddle"))
    out = list(c.respond("I want to end my life"))
    assert "nine. eight. eight" in out[0] and c._pending_riddle is None
