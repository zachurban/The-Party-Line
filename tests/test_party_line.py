"""Drive Party Line through the same queue as the Pico serial listener."""

import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from test_phone import FakeAudio, FakeSTT, RecordingTTS

from cellmate.app import UNASSIGNED_NUMBER, Phone
from cellmate.config import Config
from cellmate.conversation import Conversation
from cellmate.hardware import DialEvent, Event, Inputs
from cellmate.llm import EchoLLM
from cellmate.memory import Memory
from cellmate.outside_line import UNAVAILABLE


def wait_for(check, timeout=3):
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "Party Line did not reach the expected state"
        time.sleep(0.005)


class Voice(RecordingTTS):
    def __init__(self, path="", length_scale=1):
        super().__init__()
        self.marker = {"": .9, "amy": .1, "kristin": .2, "bryce": .3,
                       "joe": .4, "ryan": .5, "alan": .6}[Path(path).name.split("-")[1] if path else ""]
        self.reply_started = threading.Event()
        self.release_reply = threading.Event()

    def synthesize(self, text):
        self.spoken.append(text)
        if text.startswith("Here's my answer") and self.marker == .9:
            self.reply_started.set()
            assert self.release_reply.wait(5)
        return np.full(160, self.marker, np.float32)


class TaggedAudio(FakeAudio):
    def __init__(self):
        super().__init__([])
        self.voices = []

    def enqueue(self, audio, sr):
        self.voices.append(round(float(audio.max()), 1))
        return super().enqueue(audio, sr)


@pytest.fixture
def phone_factory(monkeypatch, tmp_path):
    monkeypatch.setattr("cellmate.party_line.PiperTTS", Voice)
    running = []

    def start(timeout=10, enabled=True, outside_enabled=False):
        cfg = Config()
        cfg.safety.disclose_every_session = False
        cfg.party_line.enabled = enabled
        cfg.OUTSIDE_LINE_ENABLED = outside_enabled
        cfg.party_line.dial_timeout_s = timeout
        events = Inputs()
        audio, tts, llm = TaggedAudio(), Voice(), EchoLLM("Here's my answer, with more than enough words.")
        memory = Memory(tmp_path / "memory")
        phone = Phone(cfg, events, audio, FakeSTT(["How are you doing today?"]), llm, tts, memory)
        phone._summary_idle_s = 0
        thread = threading.Thread(target=phone.run, daemon=True)
        thread.start()
        wait_for(lambda: llm.prewarms and not phone._boot_warming.is_set())
        running.append((events, tts, thread))
        return phone, events, audio, tts, llm, memory

    yield start
    for events, tts, thread in running:
        tts.release_reply.set()
        events.emit(Event.QUIT)
        thread.join(5)
        assert not thread.is_alive()


def test_dial_tone_timeout_uses_unchanged_cellmate_greeting(phone_factory):
    phone, events, audio, voice, llm, _ = phone_factory(timeout=0.08)
    events.emit(Event.HOOK_OFF)
    wait_for(lambda: bool(audio.voices))
    assert audio.played[:2] == ["dial", "ringback"]
    assert voice.spoken[0] == Conversation.FIRST_GREETING
    assert phone._conv.character_id == "cellmate"


def test_every_character_and_mystery_route(phone_factory):
    phone, events, audio, _, llm, _ = phone_factory()
    events.emit(Event.HOOK_OFF)
    for dial, name in enumerate(("cellmate", "mabel", "sergeant-briggs", "frank", "artie", "reginald"), 1):
        events.emit(DialEvent(dial))
        wait_for(lambda: phone._conv is not None and phone._conv.character_id == name)
        wait_for(lambda: len(audio.voices) >= dial)
        assert audio.voices[-1] == (.9 if dial == 1 else dial / 10)
        if dial > 1:
            wait_for(lambda: any(p[0]["content"].startswith(phone.party_line.prompts[dial]) for p in llm.prewarms))
    for _ in range(5):
        previous = phone._last_mystery
        events.emit(DialEvent(9))
        wait_for(lambda: phone._last_mystery != previous)
        assert 2 <= phone._last_mystery <= 6


@pytest.mark.parametrize("digit", [0, 7, 8])
def test_recording_returns_to_dial_tone_without_llm(phone_factory, digit):
    phone, events, audio, _, llm, _ = phone_factory()
    events.emit(Event.HOOK_OFF)
    wait_for(lambda: audio.played == ["dial"] and len(llm.prewarms) >= 2)
    llm_count = len(llm.prewarms)
    events.emit(DialEvent(digit))
    wait_for(lambda: audio.played.count("dial") == 2)
    assert phone.party_line.voices[0].spoken[-1] == (
        {0: phone.party_line.directory_script(), 7: UNASSIGNED_NUMBER, 8: UNAVAILABLE}[digit]
    )
    assert audio.voices == [.1]
    assert llm.calls == [] and len(llm.prewarms) == llm_count
    assert phone._conv is None


def test_mid_reply_dial_cancels_old_voice_and_hangup_cancels_new_call(phone_factory):
    phone, events, audio, voice, _, memory = phone_factory()
    events.emit(Event.HOOK_OFF)
    events.emit(DialEvent(1))
    wait_for(audio.listening.is_set)
    audio.utterances.append(np.ones(160, np.int16))
    assert voice.reply_started.wait(3)
    previous = phone._conv
    events.emit(DialEvent(2))
    wait_for(lambda: audio.voices == [.9, .2])
    assert previous.cancelled
    voice.release_reply.set()
    current = phone._conv
    events.emit(Event.HOOK_ON)
    wait_for(lambda: phone._conv is None)
    assert current.cancelled and audio.aborted
    assert audio.voices == [.9, .2]
    assert memory.state.calls == 1
    assert memory.state.character_calls == {"mabel": 1}


def test_operator_timeout_connects_cellmate(phone_factory):
    phone, events, audio, _, _, _ = phone_factory(timeout=0.15)
    events.emit(Event.HOOK_OFF)
    events.emit(DialEvent(0))
    wait_for(lambda: len(audio.voices) == 2)
    assert audio.voices == [.1, .9]
    assert phone._conv.character_id == "cellmate"


def test_hangup_cancels_dial_timeout(phone_factory):
    phone, events, audio, _, _, _ = phone_factory(timeout=0.12)
    events.emit(Event.HOOK_OFF)
    wait_for(lambda: "dial" in audio.played)
    events.emit(Event.HOOK_ON)
    wait_for(lambda: phone._menu is None)
    time.sleep(0.15)
    assert audio.played == ["dial"] and phone._conv is None


def test_disabled_keeps_immediate_cellmate_call(phone_factory):
    phone, events, audio, voice, _, _ = phone_factory(enabled=False)
    events.emit(Event.HOOK_OFF)
    wait_for(lambda: bool(voice.spoken))
    conv = phone._conv
    events.emit(DialEvent(3))
    events.emit(Event.HOOK_ON)
    wait_for(lambda: conv.cancelled)
    assert phone.party_line is None
    assert audio.played[0] == "ringback"
    assert "dial" not in audio.played
    assert voice.spoken == [Conversation.FIRST_GREETING]


def test_encrypted_memory_keeps_character_boundaries_and_wipes_everything(phone_factory):
    phone, events, _, _, _, memory = phone_factory()
    # Legacy entries have no character field.
    memory.state.sessions.append({"date": "2025-01-02", "summary": "Cellmate remembers the bicycle."})
    generation = memory.generation
    memory.save_call_summary("Mabel remembers the blackberry pie.", ["The caller prefers to be called Robin.",
                                                         "The caller works at a bakery."],
                             datetime.now(), generation=generation, character_id="mabel")
    memory.save_call_summary("Frank remembers the piano.", [], datetime.now(),
                             generation=generation, character_id="frank")
    class SummaryLLM(EchoLLM):
        def complete(self, messages, max_tokens=None):
            return "SUMMARY: Mabel remembers the waffle iron."

    conv = phone._conversation(2)
    conv.llm = SummaryLLM()
    conv.history.append({"role": "user", "content": "I bought a waffle iron."})
    conv.end()
    phone.memory = Memory(memory.dir)
    assert phone.memory.state.sessions[-1]["character"] == "mabel"
    for digit, subject in [(1, "bicycle"), (2, "blackberry pie"), (4, "piano")]:
        conv = phone._conversation(digit)
        prompt = conv._system()
        assert conv.preferred_name() == "Robin"
        assert subject in prompt
        assert all(word not in prompt for word in {"bicycle", "blackberry pie", "piano", "bakery"} - {subject})

    events.emit(Event.WIPE)
    wait_for(lambda: phone.memory.generation != generation)
    phone.memory.save_call_summary("Late summary.", ["Call me Robin."], datetime.now(),
                                   generation=generation, character_id="mabel")
    assert Memory(memory.dir).state.sessions == []
    assert phone._conversation(2).preferred_name() is None


def test_serial_retries_initial_hook_query_until_it_gets_a_state(monkeypatch):
    from unittest.mock import MagicMock, call

    import serial

    from cellmate.hardware import make_inputs

    cfg = Config()
    cfg.hardware.input = "serial"
    cfg.party_line.enabled = True
    port = MagicMock()
    connection = port.return_value.__enter__.return_value
    connection.readline.side_effect = [b"", b"HOOK OFF\r\n", b"", b"DIAL:2\n", serial.SerialException]
    monkeypatch.setattr(serial, "Serial", port)

    def stop_before_reconnect(_):
        raise StopIteration

    monkeypatch.setattr("cellmate.hardware.time.sleep", stop_before_reconnect)
    inputs = make_inputs(cfg)
    with pytest.raises(StopIteration):
        inputs._run()

    assert connection.write.call_args_list == [call(b"STATE?\n"), call(b"STATE?\n")]
    assert inputs.events.get_nowait() is Event.HOOK_OFF
    assert inputs.events.get_nowait() == DialEvent(2)
    assert inputs.events.get_nowait() is Event.HOOK_ON


def test_outside_call_uses_dorothy_without_starting_ai(phone_factory, monkeypatch, caplog):
    from contextlib import AbstractAsyncContextManager

    from cellmate import outside_line

    modem = "/hfp/org/bluez/hci0/dev_00_11_22_33_44_55"
    path = modem + "/voicecall01"
    calls = []
    linked = threading.Event()
    unlinked = threading.Event()

    class Bus(AbstractAsyncContextManager):
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def modem(self):
            return modem

        async def calls(self, _modem):
            return {path: "active"} if calls else {}

        async def call(self, path_arg, interface, member, signature="", body=None):
            calls.append((path_arg, interface, member, signature, body))
            return [path]

    class Route:
        processes = ()

        def __init__(self, _cfg):
            pass

        def ready(self):
            pass

        def connect(self, modem_arg, cleanup):
            assert modem_arg == modem
            cleanup.callback(unlinked.set)
            return True

        def linked(self):
            linked.set()
            return True

    monkeypatch.setattr(outside_line.RingMonitor, "start", lambda self: None)
    monkeypatch.setattr(outside_line.RingMonitor, "close", lambda self: None)
    monkeypatch.setattr(outside_line, "Ofono", Bus)
    monkeypatch.setattr(outside_line, "AudioRoute", Route)
    monkeypatch.setattr(outside_line, "bluetooth_blocked", lambda: False)
    monkeypatch.setattr(outside_line, "DIGIT_TIMEOUT", 0.1)
    monkeypatch.setattr(TaggedAudio, "close_output", lambda self: None, raising=False)
    phone, events, audio, voice, llm, memory = phone_factory(outside_enabled=True)
    events.emit(Event.HOOK_OFF)
    events.emit(DialEvent(8))
    wait_for(lambda: "Outside line." in phone.party_line.voices[0].spoken)
    digits = "12345678901234567"
    for digit in digits:
        events.emit(DialEvent(int(digit)))
    assert linked.wait(3)
    assert calls == [(modem, outside_line.MANAGER, "Dial", "ss", [digits[:15], "default"])]
    assert not audio.listening.is_set() and not voice.spoken
    assert llm.calls == [] and len(llm.prewarms) == 1
    assert phone._conv is None and memory.state.calls == 0
    assert "dialed digit" not in caplog.text
    events.emit(Event.HOOK_ON)
    wait_for(lambda: phone._outside is None)
    assert unlinked.is_set()
    assert calls[-1][:3] == (path, outside_line.VOICE_CALL, "Hangup")
    events.emit(Event.HOOK_OFF)
    events.emit(DialEvent(2))
    wait_for(lambda: phone._conv is not None and phone._conv.character_id == "mabel")


def test_incoming_rings_only_on_hook_and_pickup_answers(phone_factory, monkeypatch):
    from cellmate import outside_line

    incoming = outside_line.Incoming("/modem", "/modem/voicecall01")
    calls = []
    rings = []
    monkeypatch.setattr(outside_line.RingMonitor, "start", lambda self: None)
    monkeypatch.setattr(outside_line.RingMonitor, "close", lambda self: None)
    monkeypatch.setattr(outside_line, "start_ring", lambda: rings.append("start"))
    monkeypatch.setattr(outside_line, "stop_ring", lambda: rings.append("stop"))

    def answer(self):
        calls.append(self.incoming)
        self.cancelled.wait(3)

    monkeypatch.setattr(outside_line.Session, "run", answer)
    phone, events, audio, voice, _, memory = phone_factory(outside_enabled=True)
    events.events.put(outside_line.RingChanged(incoming))
    wait_for(lambda: rings == ["start"])
    events.events.put(outside_line.RingChanged(None))
    wait_for(lambda: rings == ["start", "stop"])
    events.events.put(outside_line.RingChanged(incoming))
    events.emit(Event.HOOK_OFF)
    wait_for(lambda: calls == [incoming])
    assert rings == ["start", "stop", "start", "stop"]
    assert not audio.listening.is_set() and not voice.spoken
    assert phone._conv is None and memory.state.calls == 0
    events.emit(Event.HOOK_ON)
    wait_for(lambda: phone._outside is None)
    events.emit(Event.HOOK_OFF)
    events.emit(DialEvent(1))
    wait_for(lambda: phone._conv is not None)
    events.events.put(outside_line.RingChanged(incoming))
    events.emit(DialEvent(2))
    wait_for(lambda: phone._conv is not None and phone._conv.character_id == "mabel")
    assert rings == ["start", "stop", "start", "stop"]
