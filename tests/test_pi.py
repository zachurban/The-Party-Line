"""The Pi build: dial decoding, resampling, tones, personas, the Realtime call and the switchboard.
No GPIO, sound card or network needed."""

import asyncio
import base64
import itertools
import json
import random
from datetime import datetime
from typing import ClassVar

import numpy as np
import pytest

from cellmate.memory import Memory
from cellmate_pi.audio import API_RATE, Downsampler, Player, Tones, Upsampler, float_to_pcm16, pcm16_to_float
from cellmate_pi.config import ConfigError, load
from cellmate_pi.dial import START, RotaryDecoder
from cellmate_pi.gpio import Digit, Event
from cellmate_pi.personas import FIRST_GREETING, ONLINE_NOTE, Directory, Persona
from cellmate_pi.phone import Phone
from cellmate_pi.realtime import CallFailed, RealtimeCall, parse_summary


# ---- dial ------------------------------------------------------------------------
def dial(decoder, n, t0=0.0, *, off_normal=True):
    events = []
    t = t0
    if off_normal:
        events.append(decoder.off_normal(True, t))
    for _ in range(n):
        t += 0.06
        events.append(decoder.pulse(False, t))
        t += 0.04
        events.append(decoder.pulse(True, t))
    t += 0.05
    if off_normal:
        events.append(decoder.off_normal(False, t))
    return [e for e in events if e is not None], t


@pytest.mark.parametrize("pulses, digit", [(1, 1), (3, 3), (9, 9), (10, 0)])
def test_dial_digits(pulses, digit):
    events, _ = dial(RotaryDecoder(), pulses)
    assert events == [START, digit]


def test_dial_without_off_normal_uses_timeout():
    d = RotaryDecoder(timeout_s=0.3)
    events, t = dial(d, 4, off_normal=False)
    assert events == [START]
    assert d.poll(t + 0.1) is None
    assert d.poll(t + 0.4) == 4


def test_dial_discards_too_many_pulses_and_bare_wind():
    events, _ = dial(RotaryDecoder(), 12)
    assert events == [START]
    d = RotaryDecoder()
    assert d.off_normal(True, 0.0) == START
    assert d.poll(5.0) is None  # wound but not released yet
    assert d.off_normal(False, 5.1) is None


# ---- audio -----------------------------------------------------------------------
def tone(freq, rate, seconds=0.5):
    t = np.arange(int(rate * seconds)) / rate
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x[200:-200]))))


def test_downsampler_keeps_speech_and_drops_aliases():
    down = Downsampler(2)
    assert rms(down(tone(1000, 48000))) == pytest.approx(0.5 / np.sqrt(2), rel=0.05)
    assert rms(Downsampler(2)(tone(16000, 48000))) < 0.01  # would alias to 8 kHz


def test_downsampler_blocks_match_one_shot():
    x = tone(700, 48000, 0.3)
    whole = Downsampler(2)(x)
    d = Downsampler(2)
    parts = np.concatenate([d(x[a:b]) for a, b in [(0, 961), (961, 1500), (1500, 7001), (7001, len(x))]])
    np.testing.assert_allclose(parts, whole, atol=1e-6)


def test_upsampler_round_trip_level():
    up = Upsampler(2)
    y = up(tone(1000, API_RATE))
    assert len(y) == 2 * int(API_RATE * 0.5)
    assert rms(y) == pytest.approx(0.5 / np.sqrt(2), rel=0.05)


def test_pcm16_round_trip():
    x = np.array([0.0, 0.5, -0.5, 1.5, -1.5], np.float32)
    y = pcm16_to_float(float_to_pcm16(x))
    np.testing.assert_allclose(y, np.clip(x, -1, 1), atol=1e-4)


def test_dial_tone_loops_seamlessly():
    d = Tones(48000, 0.12).dial()
    seam = np.concatenate([d[-5:], d[:5]])
    assert np.max(np.abs(np.diff(seam))) < 0.02


def test_player_tracks_what_was_heard_and_clears():
    p = Player(48000)
    p.play(np.ones(48000, np.float32), tag="item1")
    out = p.read(4800)
    assert out.sum() == 4800 and p.current_tag == "item1"
    assert p.played_ms("item1") == 100
    p.clear()
    assert not p.busy and p.read(10).sum() == 0
    p.loop(np.array([1, 2, 3], np.float32))
    np.testing.assert_array_equal(p.read(7), [1, 2, 3, 1, 2, 3, 1])
    assert p.busy


# ---- config and personas ------------------------------------------------------------
def test_shipped_config_loads():
    cfg = load()
    assert cfg.audio.sample_rate % 24000 == 0
    assert cfg.gpio.hook_pin not in (2, 3)  # left free for the PiSugar


def test_config_rejects_typos(tmp_path):
    p = tmp_path / "pi.toml"
    p.write_text("[gpio]\nhook_ping = 4\n")
    with pytest.raises(ConfigError, match="hook_ping"):
        load(p)


@pytest.fixture
def cfg(tmp_path):
    c = load()
    c.memory.data_dir = str(tmp_path / "var")
    c.party_line.time_line = False  # tests/test_timeline.py turns it on
    return c


@pytest.fixture
def memory(cfg):
    return Memory(cfg.path(cfg.memory.data_dir), "summaries")


def test_cellmate_persona_first_call(cfg, memory):
    d = Directory(cfg, random.Random(1))
    p = d.persona(1, memory, now=datetime(2026, 12, 9, 19, 5))
    assert p.greeting == FIRST_GREETING and p.memory_id == "cellmate" and p.voice == "cedar"
    assert "very first call" in p.instructions and ONLINE_NOTE in p.instructions
    assert "{name}" not in p.instructions
    assert "It is 7:05 PM" in p.instructions


def test_party_line_persona_and_notes(cfg, memory):
    memory.save_call_summary("Talked about the faucet.", ["Prefers to be called Alex."], datetime(2026, 12, 8),
                             generation=memory.generation, character_id="frank")
    d = Directory(cfg, random.Random(1))
    p = d.persona(4, memory)
    assert p.name == "Frank" and p.voice == "echo"
    assert "Talked about the faucet." in p.instructions
    assert "Directory: Cellmate at 1, Mabel at 2" in p.instructions


def test_each_call_gets_something_going_on_today(cfg, memory):
    d = Directory(cfg, random.Random(2))
    for dial in (1, 2, 3, 4, 5, 6):
        p = d.persona(dial, memory)
        assert "Something going on with you today:" in p.instructions
    assert len(d.characters[4].today) >= 3  # Frank's pool comes from config/party_line.toml


def test_mystery_caller_never_repeats(cfg):
    d = Directory(cfg, random.Random(3))
    picks = [d.resolve(9) for _ in range(20)]
    assert all(2 <= x <= 6 for x in picks)
    assert all(a != b for a, b in itertools.pairwise(picks))
    assert d.resolve(7) is None and d.resolve(8) is None and d.resolve(1) == 1


def test_operator_reads_directory(cfg):
    p = Directory(cfg).operator()
    assert "For Frank, dial four." in p.greeting and p.remember is False


def test_parse_summary():
    s, notes = parse_summary("SUMMARY: Fixed the faucet and felt good.\nNOTES:\n- Prefers to be called Alex.")
    assert s == "Fixed the faucet and felt good." and notes == ["Prefers to be called Alex."]


# ---- the Realtime call, against a fake socket ---------------------------------------
class FakeWS:
    """Answers like the Realtime API: session.updated, audio for a greeting, a text note."""

    def __init__(self):
        self.sent: list[dict] = []
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.closed = False

    async def send(self, raw):
        ev = json.loads(raw)
        self.sent.append(ev)
        if ev["type"] == "session.update":
            await self.inbox.put({"type": "session.updated", "session": ev["session"]})
        elif ev["type"] == "response.create":
            r = ev["response"]
            await self.inbox.put({"type": "response.created", "response": {}})
            if r.get("output_modalities") == ["text"]:
                out = [{"content": [{"type": "output_text", "text": "SUMMARY: Talked about the dial.\nNOTES:"}]}]
            else:
                pcm = base64.b64encode(float_to_pcm16(np.full(2400, 0.1, np.float32))).decode()
                await self.inbox.put({"type": "response.output_audio.delta", "item_id": "item_a", "delta": pcm})
                out = []
            await self.inbox.put({"type": "response.done",
                                  "response": {"status": "completed", "metadata": r.get("metadata"), "output": out}})

    async def close(self):
        self.closed = True
        await self.inbox.put(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        ev = await self.inbox.get()
        if ev is None:
            raise StopAsyncIteration
        return json.dumps(ev)


class FakeAudio:
    factor = 2

    def __init__(self):
        self.player = Player(48000)
        self.tones = Tones(48000, 0.1)
        self.mic: asyncio.Queue | None = None

    def listen(self):
        self.mic = asyncio.Queue()
        return self.mic

    def stop_listening(self):
        self.mic = None


def make_call(cfg, memory, monkeypatch, ws=None, persona=None):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    ws = ws or FakeWS()

    async def connector(url, key):
        assert "model=" in url and key == "sk-test"
        return ws

    persona = persona or Directory(cfg).persona(1, memory)
    return RealtimeCall(cfg, FakeAudio(), persona, memory, connector=connector), ws


def test_call_greets_streams_mic_and_saves_note(cfg, memory, monkeypatch):
    async def go():
        call, ws = make_call(cfg, memory, monkeypatch)
        await call.connect()
        session = ws.sent[0]["session"]
        assert session["audio"]["output"]["voice"] == "cedar"
        assert session["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": 24000}
        task = asyncio.create_task(call.run())
        await asyncio.sleep(0.05)
        assert call.audio.player.busy  # greeting audio arrived
        call.audio.mic.put_nowait(np.zeros(960, np.float32))
        await asyncio.sleep(0.05)
        appended = [e for e in ws.sent if e["type"] == "input_audio_buffer.append"]
        assert len(base64.b64decode(appended[0]["audio"])) == 480 * 2  # 20 ms at 24 kHz, 16-bit
        call.handle({"type": "input_audio_buffer.speech_started"})
        call.handle({"type": "conversation.item.input_audio_transcription.completed", "transcript":"Hello"})
        task.cancel()  # hang up
        await asyncio.gather(task, return_exceptions=True)
        await call.finish()
        assert ws.closed

    asyncio.run(go())
    assert memory.recent_summaries(1)[0]["summary"] == "Talked about the dial."
    assert memory.state.calls == 1


def test_barge_in_truncates_what_was_heard(cfg, memory, monkeypatch):
    async def go():
        call, ws = make_call(cfg, memory, monkeypatch)
        await call.connect()
        pcm = base64.b64encode(float_to_pcm16(np.full(24000, 0.1, np.float32))).decode()
        call.handle({"type": "response.output_audio.delta", "item_id": "item_x", "delta": pcm})
        call.audio.player.read(9600)  # 200 ms heard
        call.handle({"type": "input_audio_buffer.speech_started"})
        await asyncio.sleep(0.01)
        assert not call.audio.player.busy
        await call.close()
        return ws

    ws = asyncio.run(go())
    trunc = next(e for e in ws.sent if e["type"] == "conversation.item.truncate")
    assert trunc == {"type": "conversation.item.truncate", "item_id": "item_x", "content_index": 0,
                     "audio_end_ms": 200}


def test_forget_this_call_skips_note(cfg, memory, monkeypatch):
    async def go():
        call, _ws = make_call(cfg, memory, monkeypatch)
        await call.connect()
        call.user_spoke = True
        await call._heard("Please forget this call.")
        await call.finish()

    asyncio.run(go())
    assert memory.recent_summaries(5) == [] and memory.state.calls == 1


def test_spoken_erase_needs_code_word(cfg, memory, monkeypatch):
    memory.add_profile_note("Prefers to be called Alex.")
    wiped = []

    async def go():
        call, _ws = make_call(cfg, memory, monkeypatch)
        call.on_wipe = lambda: wiped.append(memory.wipe())
        await call.connect()
        await call._heard("Erase all memory.")
        await call._heard("burrito")  # wrong word cancels
        await call._heard("Erase all memory")

        async def sound_card():  # plays out what's queued, like the real callback
            while True:
                call.audio.player.read(4800)
                await asyncio.sleep(0.001)

        card = asyncio.create_task(sound_card())
        await asyncio.wait_for(call._heard("Taco."), 5)
        card.cancel()
        return call

    call = asyncio.run(go())
    assert len(wiped) == 1 and call.end_reason == "erased" and memory.state.profile == []


def test_missing_key_fails_cleanly(cfg, memory, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    call = RealtimeCall(cfg, FakeAudio(), Directory(cfg).persona(1, memory), memory)
    with pytest.raises(CallFailed, match="OPENAI_API_KEY"):
        asyncio.run(call.connect())


# ---- the switchboard ---------------------------------------------------------------
class FakeCall:
    log: ClassVar[list] = []

    def __init__(self, cfg, audio, persona: Persona, memory, on_wipe):
        self.persona = persona

    async def connect(self):
        FakeCall.log.append(("connect", self.persona.dial))

    async def run(self, listen=True):
        FakeCall.log.append(("run", self.persona.dial, listen))
        if not listen:
            return "done"
        await asyncio.Event().wait()

    async def finish(self, save=True):
        FakeCall.log.append(("finish", self.persona.dial, save))

    async def close(self):
        pass


def test_switchboard_routes_digits(cfg, memory):
    cfg.party_line.local_operator = False
    cfg.party_line.ring_min_s = 0
    cfg.party_line.dial_timeout_s = 0.2
    FakeCall.log = []

    async def go():
        phone = Phone(cfg, FakeAudio(), memory, Directory(cfg, random.Random(2)), call_factory=FakeCall)
        await phone.handle(Event.HOOK_OFF)
        await asyncio.sleep(0.01)
        assert phone.audio.player.busy  # dial tone
        await phone.handle(Event.DIAL_START)
        await phone.handle(Digit(0))  # operator, then dial tone again
        await asyncio.sleep(0.05)
        await phone.handle(Digit(4))
        await asyncio.sleep(0.05)
        await phone.handle(Event.HOOK_ON)
        await asyncio.sleep(0.01)
        await phone.handle(Event.HOOK_OFF)  # no digit: Cellmate after the timeout
        await asyncio.sleep(0.3)
        await phone.handle(Event.HOOK_ON)
        await asyncio.sleep(0.01)

    asyncio.run(go())
    assert FakeCall.log == [
        ("connect", 0), ("run", 0, False), ("finish", 0, False),
        ("connect", 4), ("run", 4, True), ("finish", 4, True),
        ("connect", 1), ("run", 1, True), ("finish", 1, True),
    ]


def test_switchboard_switches_lines_mid_call(cfg, memory):
    cfg.party_line.local_operator = False
    cfg.party_line.ring_min_s = 0
    cfg.party_line.dial_timeout_s = 0.2
    FakeCall.log = []

    def runs():
        return [e[1] for e in FakeCall.log if e[0] == "run"]

    async def until(cond, timeout=5.0):  # poll: tone generation is slow on a Pi Zero
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout
        while not cond():
            assert loop.time() < end, "timed out"
            await asyncio.sleep(0.01)

    async def dial(phone, digit):
        await phone.handle(Event.DIAL_START)
        await phone.handle(Digit(digit))

    async def go():
        phone = Phone(cfg, FakeAudio(), memory, Directory(cfg, random.Random(2)), call_factory=FakeCall)
        await phone.handle(Event.HOOK_OFF)
        await until(lambda: phone.audio.player.busy)  # dial tone
        await dial(phone, 1)  # Cellmate
        await until(lambda: runs() == [1])
        for digit in (1, 7, 8):  # already on the line, or not in service: the call goes on
            await dial(phone, digit)
        await until(phone._digits.empty)
        await asyncio.sleep(0.1)
        assert runs() == [1]
        await dial(phone, 3)  # switch to a Party Line character
        await until(lambda: runs() == [1, 3])
        await dial(phone, 0)  # switch to Dorothy; after the directory, dial tone again
        await until(lambda: runs() == [1, 3, 0] and phone.audio.player.busy)
        await dial(phone, 4)
        await until(lambda: runs() == [1, 3, 0, 4])
        await phone.handle(Event.HOOK_ON)
        await until(lambda: sum(e[0] == "finish" for e in FakeCall.log) == 4)

    asyncio.run(go())
    assert [e for e in FakeCall.log if e[0] != "finish"] == [
        ("connect", 1), ("run", 1, True),
        ("connect", 3), ("run", 3, True),
        ("connect", 0), ("run", 0, False),
        ("connect", 4), ("run", 4, True),
    ]
    # every call that connected was finished (its note saved) exactly once
    assert sorted(e for e in FakeCall.log if e[0] == "finish") == [
        ("finish", 0, False), ("finish", 1, True), ("finish", 3, True), ("finish", 4, True),
    ]


def test_ring_tone_is_six_seconds_and_in_range():
    ring = Tones(48000, 0.12).ring()
    assert len(ring) == 6 * 48000 and ring.dtype == np.float32
    assert 0.1 < np.abs(ring).max() <= 1.0 and not ring[2 * 48000 + 10:].any()


def _wake_test_helpers():
    def entries(kind):
        return [e[1] for e in FakeCall.log if e[0] == kind]

    async def until(cond, timeout=5.0):
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout
        while not cond():
            assert loop.time() < end, "timed out"
            await asyncio.sleep(0.01)

    return entries, until


def test_wake_call_rings_on_first_press_and_cellmate_answers(cfg, memory):
    cfg.party_line.ring_min_s = 0
    cfg.party_line.dial_timeout_s = 0.2
    cfg.party_line.wake_call = True
    FakeCall.log = []
    entries, until = _wake_test_helpers()

    async def go():
        phone = Phone(cfg, FakeAudio(), memory, Directory(cfg, random.Random(2)), call_factory=FakeCall)
        phone.wake_call = phone._asleep = True  # as run() sets them from wake_call
        player = phone.audio.player
        await phone.handle(Event.HOOK_ON)  # start-up report: handset on the cradle. Not a press.
        await phone.handle(Event.HOOK_OFF)  # lifted while asleep: no dial tone, no call
        await asyncio.sleep(0.1)
        assert not player.busy and FakeCall.log == [] and phone._line is None
        await phone.handle(Event.HOOK_ON)  # the press: Cellmate calls, connecting while it rings
        await until(lambda: entries("connect") == [1] and player.busy)
        await asyncio.sleep(0.05)
        assert entries("run") == []  # not answered yet
        await phone.handle(Digit(3))  # dialing while it rings does nothing
        await phone.handle(Event.HOOK_OFF)  # answer
        await until(lambda: entries("run") == [1])
        await phone.handle(Event.DIAL_START)  # switching lines still works
        await phone.handle(Digit(3))
        await until(lambda: entries("run") == [1, 3])
        await phone.handle(Event.HOOK_ON)  # pressing the switch mid-call hangs up...
        await until(lambda: len(entries("finish")) == 2 and phone._line is None)
        assert phone._asleep
        await phone.handle(Event.HOOK_OFF)  # ...and letting it up again starts nothing
        await asyncio.sleep(0.3)  # longer than dial_timeout_s: no dial tone, no Cellmate
        assert not player.busy and phone._line is None and entries("connect") == [1, 3]
        await phone.handle(Event.HOOK_ON)  # the next press: Cellmate calls again
        await until(lambda: entries("connect") == [1, 3, 1] and player.busy)
        await phone.handle(Event.HOOK_OFF)
        await until(lambda: entries("run") == [1, 3, 1])
        await phone.handle(Event.HOOK_ON)
        await until(lambda: len(entries("finish")) == 3 and phone._asleep)

    asyncio.run(go())
    assert entries("connect") == [1, 3, 1]  # each incoming call connects once; no dial-outs


def test_wake_call_unanswered_stops_ringing(cfg, memory):
    cfg.party_line.wake_call = True
    cfg.party_line.wake_ring_s = 0.2
    cfg.party_line.dial_timeout_s = 0.2
    cfg.party_line.ring_min_s = 0
    FakeCall.log = []
    entries, until = _wake_test_helpers()

    async def go():
        phone = Phone(cfg, FakeAudio(), memory, Directory(cfg, random.Random(2)), call_factory=FakeCall)
        phone.wake_call = phone._asleep = True
        await phone.handle(Event.HOOK_OFF)  # handset was up at start-up
        await phone.handle(Event.HOOK_ON)  # press (handset put down): rings
        await until(lambda: phone.audio.player.busy)
        await until(lambda: phone._line.done() and not phone.audio.player.busy)
        assert phone._answered is None and phone._asleep  # back to sleep
        await phone.handle(Event.HOOK_OFF)  # lifting starts nothing
        await asyncio.sleep(0.3)
        assert not phone.audio.player.busy and entries("connect") == [1]
        await phone.handle(Event.HOOK_ON)  # the next press rings again
        await until(lambda: entries("connect") == [1, 1] and phone.audio.player.busy)
        await phone.handle(Event.HOOK_OFF)  # answered this time
        await until(lambda: entries("run") == [1])
        await phone.handle(Event.HOOK_ON)
        await until(lambda: phone._asleep)

    asyncio.run(go())
    assert entries("connect") == [1, 1] and entries("run") == [1]  # the unanswered call never ran


def test_run_starts_asleep_with_wake_call(cfg, memory):
    cfg.party_line.wake_call = True

    class Inputs:
        def __init__(self, emit):
            self.emit = emit

        def start(self):
            self.emit(Event.HOOK_ON)  # handset on the cradle at boot
            self.emit(Event.QUIT)

        def close(self):
            pass

    phone = Phone(cfg, FakeAudio(), memory, Directory(cfg, random.Random(2)), call_factory=FakeCall)
    asyncio.run(phone.run(Inputs))
    assert phone.wake_call and phone._asleep and phone._line is None
