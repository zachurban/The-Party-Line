"""The Chisme Engine: store, extraction, daily drama, prompt injection, Crossed Wires. All offline."""

import asyncio
import io
import json
import random
import sqlite3

import pytest
from test_pi import FakeAudio, FakeCall, FakeWS  # the Realtime and switchboard fakes

from cellmate.memory import Memory
from cellmate_pi import chisme_engine as chisme
from cellmate_pi import daily_chisme
from cellmate_pi.config import load
from cellmate_pi.gpio import Digit, Event
from cellmate_pi.personas import Directory
from cellmate_pi.phone import Phone
from cellmate_pi.realtime import RealtimeCall

CAST = ["Dorothy", "Cellmate", "Mabel", "Sergeant Briggs", "Frank", "Artie", "Reginald"]


@pytest.fixture
def cfg(tmp_path):
    c = load()
    c.memory.data_dir = str(tmp_path / "var")
    c.chisme.enabled = True
    return c


@pytest.fixture
def memory(cfg):
    return Memory(cfg.path(cfg.memory.data_dir), "summaries")


@pytest.fixture
def store(cfg):
    return chisme.ChismeStore(cfg.path(cfg.memory.data_dir), chisme.party_line_names(cfg))


def rumor_reply(**over):
    reply = {"raw_fact": "The caller burned the toast twice.",
             "novella_spin": "Somebody burned the toast twice, and Frank sold them that cursed toaster!",
             "implicated_char": "Frank", "drama_level": 6, "mutated_from": None, "relationship": None}
    reply.update(over)
    return lambda messages: reply


async def until(cond, timeout=5.0):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not cond():
        assert loop.time() < end, "timed out"
        await asyncio.sleep(0.01)


# ---- the store ------------------------------------------------------------------------
def test_names_come_from_the_party_line(cfg):
    assert chisme.party_line_names(cfg) == CAST


def test_rumors_are_encrypted_and_handed_out_once_per_character(store):
    rid = store.add_rumor("Mabel", "plain fact", "juicy spin", "Frank", 7, heard_by=["Mabel"])
    raw = sqlite3.connect(store.path).execute("SELECT raw_fact, novella_spin, heard_by FROM rumors").fetchone()
    assert "plain fact" not in raw[0] and "juicy spin" not in raw[1] and json.loads(raw[2]) == ["Mabel"]
    assert (store.path.stat().st_mode & 0o777) == 0o600
    assert store.take_unheard("Mabel", 2) == []  # she started it
    got = store.take_unheard("Frank", 2)
    assert [r.id for r in got] == [rid] and got[0].novella_spin == "juicy spin"
    assert store.take_unheard("Frank", 2) == []  # now heard
    assert store.get([rid])[0].heard_by == ["Frank", "Mabel"]


def test_take_unheard_is_newest_first_and_limited(store):
    ids = [store.add_rumor("Mabel", f"f{i}", f"s{i}", None, 3) for i in range(4)]
    assert [r.id for r in store.take_unheard("Artie", 2)] == ids[:1:-1]
    assert [r.id for r in store.take_unheard("Artie", 2)] == ids[1::-1]


def test_wipe_shreds_the_key_and_drops_late_writes(store):
    store.add_rumor("Mabel", "f", "s", None, 3)
    store.set_relationship("Mabel", "Frank", "icy", "pie")
    generation = store.generation
    store.wipe()
    assert not store.path.exists() and not (store.dir / chisme.KEY_FILE).exists()
    assert store.recent_rumors(5) == [] and store.relationships() == []
    assert store.add_rumor("Mabel", "f", "s", None, 3, generation=generation) is None  # began before the wipe
    assert store.add_rumor("Mabel", "f", "s", None, 3) is not None


def test_canonical_names(store):
    assert store.canonical("sgt. briggs") == "Sergeant Briggs"
    assert store.canonical("MABEL") == "Mabel"
    assert store.canonical("Elvis") is None and store.canonical(None) is None


# ---- extraction and the daily drama -----------------------------------------------
def test_extract_cleans_the_reply_and_stores_it(store):
    seen = []

    def llm(messages):
        seen.append(messages)
        return {"raw_fact": "x" * 999, "novella_spin": "Scandal!", "implicated_char": "sgt briggs",
                "drama_level": 42, "relationship": {"char_a": "Mabel", "char_b": "Briggs", "status": "Secret Alliance",
                                                    "reason": "the bake sale"}}

    r = chisme.extract_chisme(store, [("Caller", "I fed the ducks."), ("Mabel", "Ducks!")],
                              source_character="Mabel", llm=llm)
    assert r.implicated_char == "Sergeant Briggs" and r.drama_level == 10 and len(r.raw_fact) == chisme.MAX_FACT
    assert r.heard_by == ["Mabel"] and not r.is_offscreen
    assert store.relationships()[0].status == "secret_alliance"
    system, user = seen[0][0]["content"], seen[0][1]["content"]
    assert "Sergeant Briggs" in system and "json" in system.lower() and "Caller: I fed the ducks." in user
    assert 'only as "a certain someone"' in system and 'never call them "the' in system


def test_extract_telephone_game_escalates(store):
    parent_id = store.add_rumor("Frank", "f", "Frank's hat is suspicious.", None, 9)
    parent = store.get([parent_id])[0]
    r = chisme.extract_chisme(store, [("Caller", "Nice hat, Frank.")], source_character="Frank",
                              llm=rumor_reply(drama_level=2, mutated_from=parent_id, implicated_char="Frank"),
                              discussed=[parent])
    assert r.drama_level == 10 and r.implicated_char is None  # escalated; can't implicate yourself


def test_extract_skips_empty_and_unsafe(store):
    assert chisme.extract_chisme(store, [], source_character="Mabel", llm=rumor_reply()) is None
    assert chisme.extract_chisme(store, [("Caller", "hi")], source_character="Mabel",
                                 llm=rumor_reply(novella_spin="")) is None
    assert store.recent_rumors(5) == []


def test_crossed_wires_extraction_names_the_eavesdropping(store):
    seen = []
    r = chisme.extract_chisme(store, [("Mabel and Frank", "Frank! Is someone there?")], source_character="x",
                              llm=lambda m: seen.append(m) or rumor_reply()(m), crossed=("Mabel", "Frank"))
    assert "eavesdropping" in seen[0][1]["content"] and r.source_character == "Mabel"
    assert "a certain someone was listening in" in seen[0][1]["content"]
    assert r.heard_by == ["Frank", "Mabel"]


def test_daily_adds_an_offscreen_development(cfg, store, capsys):
    store.add_rumor("Mabel", "f", "an old rumor", None, 3)
    reply = {"source_character": "Reginald", "implicated_char": "Sgt. Briggs", "raw_fact": "two pies",
             "novella_spin": "The Sergeant left the bake sale with two pies!", "drama_level": 8,
             "relationship": {"char_a": "Reginald", "char_b": "Sgt. Briggs", "status": "feuding", "reason": "pies"}}
    seen = []
    assert daily_chisme.run(cfg, store.dir, lambda m: seen.append(m) or reply) == 0
    assert "an old rumor" in seen[0][1]["content"]
    r = store.recent_rumors(1)[0]
    assert r.is_offscreen and (r.source_character, r.implicated_char) == ("Reginald", "Sergeant Briggs")
    assert r.heard_by == ["Reginald", "Sergeant Briggs"]
    rel = store.relationships()[0]
    assert (rel.char_a, rel.char_b, rel.status) == ("Reginald", "Sergeant Briggs", "feuding")
    assert "two pies" not in capsys.readouterr().out  # the gossip itself is never printed


def test_daily_rejects_a_one_person_feud(store):
    with pytest.raises(chisme.ChismeError):
        chisme.run_daily(store, llm=lambda m: {"source_character": "Mabel", "implicated_char": "Mabel",
                                               "novella_spin": "x", "drama_level": 3})


def test_chat_json_sends_json_mode(monkeypatch):
    sent = {}

    def urlopen(req, timeout):
        sent.update(json.loads(req.data), auth=req.headers["Authorization"], timeout=timeout)
        body = {"choices": [{"message": {"content": json.dumps({"ok": True})}}]}
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(chisme.urllib.request, "urlopen", urlopen)
    out = chisme.chat_json([{"role": "user", "content": "hi"}], model="gpt-4o-mini", api_key="sk-x",
                           url="https://example.invalid", timeout=3)
    assert out == {"ok": True}
    assert sent["model"] == "gpt-4o-mini" and sent["response_format"] == {"type": "json_object"}
    assert sent["auth"] == "Bearer sk-x" and sent["timeout"] == 3
    with pytest.raises(chisme.ChismeError):
        chisme.chat_json([], model="m", api_key="", url="u", timeout=1)


# ---- prompt injection on dial -------------------------------------------------------
def test_dialed_character_gets_the_chisme_block_once(cfg, memory, store):
    store.add_rumor("Cellmate", "toast", "The toaster plot thickens!", "Frank", 6, heard_by=["Cellmate"])
    store.set_relationship("Mabel", "Frank", "suspicious", "the toaster")
    d = Directory(cfg, random.Random(1), chisme_store=store)
    mabel = d.persona(2, memory)
    block = mabel.instructions.split("## CURRENT PARTY LINE CHISME", 1)[1]
    assert "The toaster plot thickens!" in block and "Weaponized sweetheart" in block
    assert "Frank and Mabel: suspicious (the toaster)" in block and "never about anything else" in block
    assert len(mabel.chisme_ids) == 1
    again = d.persona(2, memory)
    assert "The toaster plot thickens!" not in again.instructions and again.chisme_ids == ()
    assert "Chaotic confidant" not in d.persona(1, memory).instructions  # Cellmate started it: nothing new


def test_no_chisme_no_block(cfg, memory):
    d = Directory(cfg, random.Random(1))
    assert "CHISME" not in d.persona(2, memory).instructions and d.resolve(8) is None
    assert d.operator().aside == ""


def test_dorothy_gets_an_aside(cfg, store):
    store.add_rumor("Mabel", "f", "Artie was seen whispering to a mailbox.", "Artie", 5)
    op = Directory(cfg, random.Random(1), chisme_store=store).operator()
    assert "mailbox" in op.aside and "never, ever listen in" in op.aside and op.chisme_ids


# ---- dial 8: Crossed Wires -------------------------------------------------------------
def test_crossed_wires_prefers_an_implicated_rumor(cfg, memory, store):
    store.add_rumor("Mabel", "f", "Mabel says Briggs stole a pie.", "Sergeant Briggs", 4)
    store.add_rumor("Frank", "f", "Frank is bored.", None, 9)
    d = Directory(cfg, random.Random(1), chisme_store=store)
    assert d.resolve(8) == 8
    p = d.persona(8, memory)
    assert p.scene_pair == ("Mabel", "Sergeant Briggs") and p.greeting == "" and not p.remember
    assert p.scene_turns == cfg.chisme.crossed_wires_turns and p.voice == "coral"
    assert "stole a pie" in p.instructions and "gasp" in p.instructions and "already in progress" in p.instructions
    assert store.get(p.chisme_ids)[0].heard_by == ["Mabel", "Sergeant Briggs"]


def test_crossed_wires_falls_back_to_a_feud_then_anyone(cfg, memory, store):
    d = Directory(cfg, random.Random(1), chisme_store=store)
    store.set_relationship("Frank", "Artie", "feuding", "the radio antenna")
    assert set(d.persona(8, memory).scene_pair) == {"Frank", "Artie"}
    store.wipe()
    pair = d.persona(8, memory).scene_pair
    assert len(set(pair)) == 2 and set(pair) <= set(CAST[2:])


def test_crossed_wires_call_opens_at_once_and_argues_until_someone_speaks(cfg, memory, store, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    cfg.chisme.crossed_wires_turns = 2
    persona = Directory(cfg, random.Random(1), chisme_store=store).persona(8, memory)

    async def go(speak_after_first: bool):
        ws = FakeWS()

        async def connector(url, key):
            return ws

        call = RealtimeCall(cfg, FakeAudio(), persona, memory, connector=connector)
        await call.connect()
        task = asyncio.create_task(call.run())
        for _ in range(100):  # nobody reads the fake earpiece, so empty it by hand
            await asyncio.sleep(0.03)
            call.audio.player.clear()
            if speak_after_first and len(scene(ws)) == 1:
                call.handle({"type": "input_audio_buffer.speech_started"})
        call.handle({"type": "response.output_audio_transcript.done", "transcript": "Frank! Who's there?"})
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await call.close()
        return ws, call

    def scene(ws):
        return [e for e in ws.sent if e["type"] == "response.create"
                and e["response"]["metadata"]["purpose"] == "scene"]

    ws, call = asyncio.run(go(False))
    assert ws.sent[1]["type"] == "response.create"  # straight after session.update: no waiting for the caller
    assert all("instructions" not in e["response"] for e in scene(ws))  # the scene lives in the session
    assert len(scene(ws)) == 3  # the opening and two more rounds, then it stops
    assert call.transcript == [(" and ".join(persona.scene_pair), "Frank! Who's there?")]
    ws, _ = asyncio.run(go(True))
    assert len(scene(ws)) == 1  # the caller spoke up: no more automatic rounds


def test_dorothy_says_her_aside_after_the_directory(cfg, memory, store, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    store.add_rumor("Mabel", "f", "Artie was seen whispering to a mailbox.", "Artie", 5)
    op = Directory(cfg, random.Random(1), chisme_store=store).operator()

    async def go():
        ws = FakeWS()

        async def connector(url, key):
            return ws

        call = RealtimeCall(cfg, FakeAudio(), op, memory, connector=connector)
        await call.connect()
        task = asyncio.create_task(call.run(listen=False))
        while not task.done():
            await asyncio.sleep(0.02)
            call.audio.player.clear()
        await call.close()
        return ws, task.result()

    ws, reason = asyncio.run(go())
    creates = [e["response"] for e in ws.sent if e["type"] == "response.create"]
    assert reason == "done" and [c["metadata"]["purpose"] for c in creates] == ["greeting", "aside"]
    assert creates[1]["instructions"] == op.aside


# ---- the switchboard ----------------------------------------------------------------------
class ChattyCall(FakeCall):
    forget = False

    def __init__(self, cfg, audio, persona, memory, on_wipe):
        super().__init__(cfg, audio, persona, memory, on_wipe)
        self.transcript = [("Caller", "I fed the ducks.")]
        self.user_spoke = True


def test_hang_up_extracts_a_rumor_in_the_background_and_8_is_crossed_wires(cfg, memory, store):
    cfg.party_line.ring_min_s = 0
    cfg.party_line.dial_timeout_s = 0.2
    FakeCall.log = []
    seen = []

    async def go():
        d = Directory(cfg, random.Random(1), chisme_store=store)
        phone = Phone(cfg, FakeAudio(), memory, d, call_factory=ChattyCall)
        phone.chisme_llm = lambda m: seen.append(m) or rumor_reply()(m)
        await phone.handle(Event.HOOK_OFF)
        await until(lambda: phone.audio.player.busy)
        await phone.handle(Digit(2))  # Mabel
        await until(lambda: ("run", 2, True) in FakeCall.log)
        await phone.handle(Event.DIAL_START)
        await phone.handle(Digit(8))  # switch to the crossed line
        await until(lambda: ("run", 8, True) in FakeCall.log)
        await phone.handle(Event.HOOK_ON)
        await until(lambda: len(store.recent_rumors(5)) == 2)
        return phone

    phone = asyncio.run(go())
    newest, first = store.recent_rumors(2)
    assert first.source_character == "Mabel" and "between the caller and Mabel" in seen[0][1]["content"]
    assert len(newest.heard_by) == 2 and "eavesdropping" in seen[1][1]["content"]
    phone.wipe()
    assert store.recent_rumors(5) == [] and not store.path.exists()


def test_forget_this_call_means_no_rumor(cfg, memory, store):
    cfg.party_line.ring_min_s = 0

    class ForgetfulCall(ChattyCall):
        forget = True

    async def go():
        phone = Phone(cfg, FakeAudio(), memory, Directory(cfg, random.Random(1), chisme_store=store),
                      call_factory=ForgetfulCall)
        phone.chisme_llm = rumor_reply()
        await phone.handle(Event.HOOK_OFF)
        await until(lambda: phone.audio.player.busy)
        await phone.handle(Digit(2))
        await asyncio.sleep(0.1)
        await phone.handle(Event.HOOK_ON)
        await asyncio.sleep(0.2)
        if phone._background:
            await asyncio.wait(phone._background, timeout=2)

    asyncio.run(go())
    assert store.recent_rumors(5) == []
