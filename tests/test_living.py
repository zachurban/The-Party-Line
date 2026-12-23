# ruff: noqa: F811
import asyncio

import pytest
from test_pi import FakeAudio, FakeCall, cfg, make_call, memory  # noqa: F401

from cellmate_pi.gpio import Event
from cellmate_pi.personas import Directory
from cellmate_pi.phone import Phone


@pytest.mark.parametrize("words", [None, "Forget this call", ""])
def test_late_privacy(cfg, memory, monkeypatch, words):
    async def exercise():
        call, ws = make_call(cfg, memory, monkeypatch)
        await call.connect()
        call.handle({"type": "input_audio_buffer.speech_started", "item_id": "a"})
        end = asyncio.create_task(call.finish())
        await asyncio.sleep(0.01)
        call.audio.player.loop(call.audio.tones.dial())
        call.handle({"type": "input_audio_buffer.speech_started", "item_id": "a"})
        if words is not None:
            call.handle(
                {"type": "conversation.item.input_audio_transcription.completed", "item_id": "a", "transcript": words}
            )
        await end
        assert call.forget and ws.closed and call.audio.player.busy
        assert not memory.recent_summaries(2)

    asyncio.run(exercise())


def test_hook_burst(cfg, memory):
    async def exercise():
        phone = Phone(cfg, FakeAudio(), memory, Directory(cfg), FakeCall)
        phone.wake_call = phone._asleep = True
        for _ in range(1000):
            for edge in (Event.HOOK_OFF, Event.HOOK_ON, Event.HOOK_OFF, Event.HOOK_ON):
                await phone.handle(edge)
            assert phone._line is None and phone._answered is None
        assert len(asyncio.all_tasks()) == 1

    asyncio.run(exercise())


def test_operator_disconnect(cfg, memory, monkeypatch):
    async def exercise():
        call, ws = make_call(cfg, memory, monkeypatch, persona=Directory(cfg).operator())
        await call.connect()
        await ws.close()
        assert await asyncio.wait_for(call.run(listen=False), 1) == "disconnected"
        await call.close()

    asyncio.run(exercise())


def test_dorothy_offline(tmp_path):
    from cellmate_pi.announcements import clip

    audio = FakeAudio()
    assert len(clip("directory", audio)) > 480000
    assert len(clip("directory", audio, tmp_path)) == len(audio.tones.sit())


def test_bellweather(cfg, memory):
    from datetime import datetime, timedelta

    from cellmate_pi.world import STORIES, context, episode

    day = datetime(2026, 12, 12)
    d = Directory(cfg)
    assert len(set(STORIES)) >= 20
    for n in range(1, 7):
        p = d.persona(n, memory, day)
        assert episode(day.date()) in p.instructions
        assert (
            p.instructions.split("today:")[-1]
            == Directory(cfg).persona(n, memory, day).instructions.split("today:")[-1]
        )
    assert episode(day.date()) != episode((day + timedelta(days=1)).date())
    assert len(context(day.date(), 1, 60).encode()) <= 60


def test_room_does_not_key_mic():
    from cellmate_pi.ambience import Room

    p = FakeAudio().player
    for n in range(7):
        p.room = Room(p.rate, n, 0.01)
        p.room.offset = 0
        assert p.read(960).any()
        assert not p.busy and not p.recently_active(0.1)


def test_party_interrupt(cfg, memory, monkeypatch):
    from test_pi import FakeWS

    from cellmate_pi.party import Party

    monkeypatch.setenv("OPENAI_API_KEY", "test")

    async def exercise():
        sockets = []

        async def connect(*args):
            sockets.append(FakeWS())
            return sockets[-1]

        d = Directory(cfg)
        assert d.resolve(7) is None
        cfg.party_line.living_seven = True
        assert d.resolve(7) == 7
        party = Party(cfg, FakeAudio(), d, memory, lambda: None, connect)
        await party.connect()
        task = asyncio.create_task(party.run())
        await asyncio.sleep(0.05)
        a, b = party.voices
        assert a.persona.voice != b.persona.voice
        a.handle({"type": "input_audio_buffer.speech_started"})
        assert not party.audio.player.busy
        a.handle({"type": "conversation.item.input_audio_transcription.completed", "transcript": "Frank?"})
        await asyncio.sleep(0.4)
        assert party.current is b
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await party.close()
        assert all(s.closed for s in sockets)

    asyncio.run(exercise())


def test_schedule(cfg, memory):
    from datetime import datetime, timedelta

    cfg.callbacks.enabled = True
    cfg.party_line.wake_ring_s = 0.01
    phone = Phone(cfg, FakeAudio(), memory, Directory(cfg), FakeCall)
    night = datetime(2026, 12, 12, 21)
    morning = night + timedelta(hours=13)
    phone.schedule.request(2, night)
    assert phone.schedule.due(night + timedelta(hours=1)) is None
    phone.schedule.cancel()
    assert phone.schedule.due(morning) is None

    async def exercise():
        FakeCall.log = []
        phone.schedule.request(2, night)
        phone.off_hook = True
        phone._check_schedule(morning)
        assert not phone._line
        phone.off_hook = False
        phone._check_schedule(morning)
        await phone._line
        assert not FakeCall.log and not phone.audio.mic

    asyncio.run(exercise())


def test_private_settings(cfg, memory):
    from datetime import datetime

    from cellmate_pi.privacy import LocalMemory

    memory.save_call_summary("test fixture", [], datetime(2000, 1, 1), generation=0)
    cfg.memory.send_prior = False
    assert "test fixture" not in Directory(cfg).persona(1, memory).instructions
    cfg.memory.retention_days = 10
    assert not LocalMemory(cfg).recent_summaries(1)


def test_battery(cfg, tmp_path):
    from cellmate_pi.diagnostics import battery

    cfg.battery_path = str(tmp_path)
    assert battery(cfg) is None
    (tmp_path / "capacity").write_text("6")
    (tmp_path / "status").write_text("Discharging")
    assert battery(cfg) == (6, False)
    (tmp_path / "status").write_text("Charging")
    assert battery(cfg) == (6, True)


def test_thousand_sessions(cfg, memory, monkeypatch):
    import gc
    import tracemalloc

    async def exercise():
        tracemalloc.start()
        persona = Directory(cfg).persona(1, memory)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        for i in range(1000):
            with monkeypatch.context() as patch:
                call, ws = make_call(cfg, memory, patch, persona=persona)
            await call.connect()
            task = asyncio.create_task(call.run())
            for _ in range(20):
                await asyncio.sleep(0)
                if call.audio.player.busy:
                    break
            assert call.audio.player.busy
            if i % 2:
                await ws.close()
                assert await task == "disconnected"
            else:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            await call.finish(save=False)
            call.audio.player.clear()
            assert ws.closed and not call.audio.player.busy and call.audio.mic is None
            assert len(asyncio.all_tasks()) == 1
            if i in (99, 999):
                gc.collect()
                current, peak = tracemalloc.get_traced_memory()
                if i == 99:
                    warm = current
                else:
                    print("traced growth and peak bytes", current - warm, peak)
                    assert current - warm < 2_000_000
        tracemalloc.stop()

    asyncio.run(exercise())


@pytest.mark.parametrize("error, attempts", [(TimeoutError, 2), (ConnectionError, 2), (ValueError, 1)])
def test_bounded_retry(cfg, memory, monkeypatch, error, attempts):
    from cellmate_pi.realtime import CallFailed

    async def exercise():
        call, _ = make_call(cfg, memory, monkeypatch)
        count = 0

        async def fail(*args):
            nonlocal count
            count += 1
            raise error

        call._connector = fail
        with pytest.raises(CallFailed):
            await call.connect()
        assert count == attempts

    asyncio.run(exercise())


def test_local_directory_switch_and_physical_wipe(cfg, memory):
    from cellmate_pi.gpio import Digit

    async def exercise():
        FakeCall.log = []
        cfg.party_line.ring_min_s = 0
        phone = Phone(cfg, FakeAudio(), memory, Directory(cfg), FakeCall)
        await phone.handle(Event.HOOK_OFF)
        await asyncio.sleep(0.02)
        await phone.handle(Digit(0))
        await asyncio.sleep(0.08)
        assert not FakeCall.log
        assert phone.audio.player.read(960).any() or phone.audio.player.busy
        await phone.handle(Digit(3))
        for _ in range(100):
            if ("run", 3, True) in FakeCall.log:
                break
            await asyncio.sleep(0.01)
        assert ("run", 3, True) in FakeCall.log
        await phone.handle(Event.WIPE)
        await asyncio.sleep(0.01)
        assert memory.generation == 1 and phone._line is not None  # "erased", then dial tone again
        await phone.handle(Event.HOOK_ON)
        assert not phone.audio.player.busy

    asyncio.run(exercise())


def test_late_wipe_during_finish(cfg, memory, monkeypatch):
    async def exercise():
        phone = Phone(cfg, FakeAudio(), memory, Directory(cfg))
        call, ws = make_call(cfg, memory, monkeypatch)
        await call.connect()
        call.handle({"type": "input_audio_buffer.speech_started", "item_id": "late"})
        job = phone._spawn(phone._wrap_up(call, call.persona, save=True))
        phone._finishing[job] = call
        await asyncio.sleep(0)
        phone.wipe()
        await asyncio.gather(*phone._background, return_exceptions=True)
        assert ws.closed and not memory.recent_summaries(2)

    asyncio.run(exercise())


def test_no_second_unsolicited_after_restart(cfg, tmp_path):
    from datetime import datetime

    from cellmate_pi.callbacks import Schedule

    cfg.callbacks.enabled = cfg.callbacks.unsolicited = True
    path = tmp_path / "quota"
    assert Schedule(cfg.callbacks, quota_path=path).due(datetime(2026, 12, 12, 12))
    assert Schedule(cfg.callbacks, quota_path=path).due(datetime(2026, 12, 12, 16)) is None


def test_critical_stop_is_local(cfg, memory, tmp_path):
    class Inputs:
        closed = False

        def start(self):
            pass

        def close(self):
            self.closed = True

    inputs = Inputs()
    cfg.battery_path = str(tmp_path)
    cfg.stop_on_critical = True
    (tmp_path / "capacity").write_text("5")
    (tmp_path / "status").write_text("Discharging")
    phone = Phone(cfg, FakeAudio(), memory, Directory(cfg))
    assert asyncio.run(phone.run(lambda post: inputs)) == 78
    assert inputs.closed


def test_daily_process_cannot_recreate_after_wipe(tmp_path):
    from cellmate_pi.chisme_engine import ChismeStore

    timer = ChismeStore(tmp_path, ["Frank", "Mabel"])
    phone = ChismeStore(tmp_path, ["Frank", "Mabel"])
    before = timer.generation
    phone.wipe()
    assert timer.add_rumor("Frank", "fiction", "spin", "Mabel", 2, generation=before) is None
    assert not timer.set_relationship("Frank", "Mabel", "icy", "pie", generation=before)
    assert not timer.path.exists()
