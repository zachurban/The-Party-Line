# ruff: noqa: F811
"""Regressions from the review of the Living Exchange change: things a real phone call would hit."""

import asyncio
import base64
import json
import random

import numpy as np
from test_pi import FakeAudio, FakeCall, FakeWS, cfg, make_call, memory  # noqa: F401

from cellmate_pi.audio import float_to_pcm16
from cellmate_pi.gpio import Digit, Event
from cellmate_pi.personas import Directory
from cellmate_pi.phone import Phone


async def until(cond, timeout=5.0):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not cond():
        assert loop.time() < end, "timed out"
        await asyncio.sleep(0.01)


def delta(seconds: float, item="item_long") -> dict:
    pcm = base64.b64encode(float_to_pcm16(np.full(int(24000 * seconds), 0.1, np.float32))).decode()
    return {"type": "response.output_audio.delta", "item_id": item, "delta": pcm}


# 1. a long reply arrives faster than real time: cut it short, keep the call
def test_long_reply_overflow_keeps_the_call(cfg, memory, monkeypatch):
    async def go():
        call, ws = make_call(cfg, memory, monkeypatch)
        await call.connect()
        call.handle({"type": "response.created", "response": {}})
        for _ in range(40):  # 40 s: a long story, all queued at once
            call.handle(delta(1.0))
        assert call.audio.player.busy and not call._ended.is_set()
        for _ in range(100):  # far beyond the cap
            call.handle(delta(1.0))
        await asyncio.sleep(0.05)
        assert not call._ended.is_set() and not call.forget
        assert any(e["type"] == "response.cancel" for e in ws.sent)
        queued = sum(len(x) for x, _ in call.audio.player._queue)
        call.handle(delta(1.0))  # the rest of the cut reply is dropped
        assert sum(len(x) for x, _ in call.audio.player._queue) == queued
        call.handle({"type": "response.created", "response": {}})  # the next reply plays again
        call.audio.player.clear()
        call.handle(delta(0.5, "item_next"))
        assert call.audio.player.busy
        await call.close()

    asyncio.run(go())


# 2. an error or a failed response after setup spoils one request, not the call
def test_errors_after_setup_are_not_fatal(cfg, memory, monkeypatch):
    async def go():
        call, _ = make_call(cfg, memory, monkeypatch)
        await call.connect()
        call.handle({"type": "error", "error": {"type": "invalid_request_error",
                                                "code": "invalid_value", "message": "truncate past the end"}})
        call.handle({"type": "response.done", "response": {"status": "failed", "metadata": None,
                                                           "status_details": {"error": {"code": "server_error"}}}})
        assert not call._ended.is_set()
        call.handle({"type": "error", "error": {"code": "session_expired"}})
        assert call._ended.is_set() and call.end_reason == "API error"
        await call.close()

    asyncio.run(go())


def test_error_before_setup_still_fails_the_connect(cfg, memory, monkeypatch):
    class Refusing(FakeWS):
        async def send(self, raw):
            ev = json.loads(raw)
            self.sent.append(ev)
            if ev["type"] == "session.update":
                await self.inbox.put({"type": "error", "error": {"code": "invalid_value"}})

    async def go():
        call, _ = make_call(cfg, memory, monkeypatch, ws=Refusing())
        try:
            await call.connect()
        except Exception as e:  # noqa: BLE001
            return type(e).__name__
        return "connected"

    assert asyncio.run(go()) == "CallFailed"


# 3. a cough or handset noise (blank transcript) doesn't make the call forgettable; a failed one does
def test_blank_transcript_is_not_forget(cfg, memory, monkeypatch):
    def said(call, item, words, kind="completed"):
        call.handle({"type": "input_audio_buffer.committed", "item_id": item})
        call.handle({"type": f"conversation.item.input_audio_transcription.{kind}", "item_id": item,
                     "transcript": words})

    async def go():
        call, _ = make_call(cfg, memory, monkeypatch)
        said(call, "i1", " ")  # a cough mid-call
        assert not call.forget and not call.pending
        said(call, "i2", None, "failed")
        assert call.forget
        call2, _ = make_call(cfg, memory, monkeypatch)
        said(call2, "i3", "Forget this call.")
        assert call2.forget
        call3, _ = make_call(cfg, memory, monkeypatch)
        call3.hung_up = True
        said(call3, "i4", "")  # cut off by the hook: might have been "forget this call"
        assert call3.forget
        await asyncio.sleep(0)

    asyncio.run(go())


# 5. the hang-up acknowledgement times out: no note, but the call still counts
def test_ack_timeout_still_counts_the_call(cfg, memory, monkeypatch):
    class Silent(FakeWS):
        updates = 0

        async def send(self, raw):
            ev = json.loads(raw)
            if ev["type"] == "session.update":
                self.updates += 1
                if self.updates > 1:  # the hang-up acknowledgement never comes
                    self.sent.append(ev)
                    return
            await super().send(raw)

    async def go():
        call, _ = make_call(cfg, memory, monkeypatch, ws=Silent())
        await call.connect()
        call.sent_audio = True
        call.user_spoke = True
        await call.finish()
        return call

    call = asyncio.run(go())
    assert memory.state.calls == 1 and call.forget
    assert memory.recent_summaries(1) == []


# 6. a slow network: the socket open and the session confirmation each get their own timeout
def test_slow_open_and_slow_session_still_connect(cfg, memory, monkeypatch):
    cfg.openai.connect_timeout_s = 1.0

    class SlowSession(FakeWS):
        async def send(self, raw):
            if json.loads(raw)["type"] == "session.update":
                await asyncio.sleep(0.7)
            await super().send(raw)

    async def go():
        call, _ = make_call(cfg, memory, monkeypatch, ws=SlowSession())
        slow_open = call._connector

        async def connector(url, key):
            await asyncio.sleep(0.7)
            return await slow_open(url, key)

        call._connector = connector
        await call.connect()  # 0.7 s + 0.7 s: over one connect_timeout_s, under each
        await call.close()

    asyncio.run(go())


# 4. switching lines quickly: every call's wrap-up runs, two at a time
def test_quick_switches_queue_every_wrap_up(cfg, memory):
    cfg.party_line.ring_min_s = 0
    cfg.party_line.dial_timeout_s = 0.2
    FakeCall.log = []
    running = {"now": 0, "most": 0}

    class SlowFinish(FakeCall):
        async def finish(self, save=True):
            running["now"] += 1
            running["most"] = max(running["most"], running["now"])
            await asyncio.sleep(0.3)
            running["now"] -= 1
            FakeCall.log.append(("finish", self.persona.dial, save))

    async def go():
        phone = Phone(cfg, FakeAudio(), memory, Directory(cfg, random.Random(2)), call_factory=SlowFinish)
        await phone.handle(Event.HOOK_OFF)
        await until(lambda: phone.audio.player.busy)
        await phone.handle(Digit(2))
        for d in (3, 4, 5):
            await until(lambda d=d: ("run", d - 1, True) in FakeCall.log)
            await phone.handle(Event.DIAL_START)
            await phone.handle(Digit(d))
        await until(lambda: ("run", 5, True) in FakeCall.log)
        await phone.handle(Event.HOOK_ON)
        await until(lambda: len([e for e in FakeCall.log if e[0] == "finish"]) == 4)

    asyncio.run(go())
    assert sorted(e[1] for e in FakeCall.log if e[0] == "finish") == [2, 3, 4, 5]
    assert running["most"] <= 2


# minor: the wipe button with the handset up gives dial tone again after "erased"
def test_wipe_button_with_handset_up_returns_to_dial_tone(cfg, memory):
    cfg.party_line.dial_timeout_s = 5

    async def go():
        phone = Phone(cfg, FakeAudio(), memory, Directory(cfg, random.Random(2)), call_factory=FakeCall)
        await phone.handle(Event.HOOK_OFF)
        await until(lambda: phone.audio.player.busy)
        await phone.handle(Event.WIPE)
        assert phone._line is not None and not phone._line.done()
        phone.audio.player.clear()  # nobody reads the fake earpiece: pretend "erased" finished
        await until(lambda: phone.audio.player._loop is not None)  # dial tone again
        await phone.handle(Event.HOOK_ON)

    asyncio.run(go())
