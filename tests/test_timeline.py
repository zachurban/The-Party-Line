# ruff: noqa: F811
"""Dial 7, then a year. No network, sound card or real recordings."""

import asyncio
import random
import shutil
import subprocess
import sys
import wave
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pytest
from test_pi import FakeAudio, FakeCall, FakeWS, cfg, memory  # noqa: F401

from cellmate_pi import timeline
from cellmate_pi.announcements import ROOT as CLIPS
from cellmate_pi.announcements import clip, has
from cellmate_pi.config import ConfigError, load
from cellmate_pi.gpio import Digit, Event
from cellmate_pi.personas import ONLINE_NOTE, Directory
from cellmate_pi.phone import Phone
from cellmate_pi.realtime import RealtimeCall

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def on(cfg):
    cfg.party_line.time_line = True
    cfg.party_line.ring_min_s = 0
    FakeCall.log = []
    return cfg


def write_wav(path, seconds, rate=24000):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes(np.full(int(rate * seconds), 8000, "<i2").tobytes())


async def until(cond, timeout=8.0):
    end = asyncio.get_running_loop().time() + timeout
    while not cond():
        assert asyncio.get_running_loop().time() < end, "timed out"
        await asyncio.sleep(0.005)


async def dial(phone, digits):
    for d in digits:
        await phone.handle(Event.DIAL_START)
        await phone.handle(Digit(int(d)))


class Rig:
    """A phone off the hook, with a sound card that plays everything at once and notes what it played."""

    def __init__(self, cfg, memory, factory=FakeCall, *, card=True):
        self.audio, self.heard, self.personas, self.calls = FakeAudio(), [], [], []
        play = self.audio.player.play

        def note(samples, tag="audio"):
            self.heard.append((tag, len(samples)))
            play(samples, tag)

        self.audio.player.play = note

        def build(cfg, audio, persona, memory, on_wipe):
            self.personas.append(persona)
            self.calls.append(factory(cfg, audio, persona, memory, on_wipe=on_wipe))
            return self.calls[-1]

        self.phone = Phone(cfg, self.audio, memory, Directory(cfg, random.Random(1)), call_factory=build)
        self.card = card

    async def __aenter__(self):
        async def sound_card():
            while True:
                self.audio.player.read(48000)
                await asyncio.sleep(0.001)

        self.task = asyncio.create_task(sound_card()) if self.card else None
        await self.phone.handle(Event.HOOK_OFF)
        await until(lambda: self.audio.player._loop is not None)  # dial tone
        return self

    async def __aexit__(self, *exc):
        await self.phone.handle(Event.HOOK_ON)
        await asyncio.sleep(0.05)
        if self.task:
            self.task.cancel()

    def ran(self):
        return [e[1] for e in FakeCall.log if e[0] == "run"]


# ---- packs -----------------------------------------------------------------------------
def test_shipped_config_and_packs():
    c = load()
    assert c.party_line.time_line and not c.party_line.living_seven
    packs = timeline.load_packs(c.path(timeline.PACKS))
    assert set(packs) == {int(p.stem) for p in c.path(timeline.PACKS).glob("*.toml")}  # none was rejected
    assert 1945 in packs
    for year, pack in packs.items():
        assert has(f"year_{year}") and has(f"after_{year}")
        assert str(year) in pack.when and pack.broadcast["seconds"] <= timeline.MAX_BROADCAST_S
    for name in ("directory", "year_ask", "year_invalid", "year_nearest", "year_1945", "after_1945"):
        audio = FakeAudio()
        assert len(clip(name, audio)) != len(audio.tones.sit()), name  # plays, and under the 25 s limit


def test_no_broadcast_is_committed():
    assert not list((REPO / "assets/timeline").glob("*.wav"))
    assert all(p.stem.split("_")[0] in ("year", "after") for p in CLIPS.glob("*_*.wav"))


def test_both_sevens_is_an_error(tmp_path):
    p = tmp_path / "pi.toml"
    p.write_text("[party_line]\ntime_line = true\nliving_seven = true\n")
    with pytest.raises(ConfigError, match="dial 7"):
        load(p)


def test_broken_pack_is_left_out(tmp_path):
    good = (REPO / "assets/timeline/1945.toml").read_text()
    (tmp_path / "1945.toml").write_text(good)
    (tmp_path / "1950.toml").write_text(good)  # says 1945 inside
    (tmp_path / "1960.toml").write_text("year = ")
    (tmp_path / "1970.toml").write_text("year = 1970")
    assert list(timeline.load_packs(tmp_path)) == [1945]


def test_years(on):
    line = Directory(on).timeline
    today = date(2026, 12, 23)
    assert [line.valid(y, today) for y in (0, 1875, 1876, 2026, 2027)] == [False, False, True, True, False]
    line.packs = {1929: "a", 1945: "b", 1969: "c"}
    assert [line.nearest(y) for y in (1876, 1937, 1945, 1958, 2026)] == ["a", "a", "b", "c", "c"]


def test_persona_lives_in_its_year_and_people_take_turns(on, memory):
    memory.save_call_summary("Talked about the faucet.", [], datetime(2026, 12, 8),
                             generation=memory.generation, character_id="time-line")
    d = Directory(on, random.Random(4))
    pack = d.timeline.packs[1945]
    people = [d.year_persona(pack) for _ in range(4)]
    assert people[0].name != people[1].name and [p.name for p in people[:2]] == [p.name for p in people[2:]]
    for p in people:
        assert p.dial == 7 and p.year == 1945 and not p.remember
        assert "August 14, 1945" in p.instructions and p.greeting in p.instructions
        assert ONLINE_NOTE in p.instructions and "nine eight eight" in p.instructions
        assert "faucet" not in p.instructions and "https://" not in p.instructions
        assert str(date.today().year) not in p.instructions and "Bellweather" not in p.instructions


def test_off_means_not_in_service(cfg):
    d = Directory(cfg)
    assert d.timeline is None and d.resolve(7) is None


# ---- calls -----------------------------------------------------------------------------
def test_dial_a_year_then_dorothy_then_another_line(on, memory):
    write_wav(Path(on.memory.data_dir) / "timeline/1945.wav", 10)

    async def go():
        async with Rig(on, memory) as rig:
            await dial(rig.phone, "71945")
            await until(lambda: rig.ran() == [7])
            assert rig.personas[0].year == 1945
            tags = [t for t, _ in rig.heard]
            assert tags[-3:] == ["operator", "tone", "broadcast"]
            assert rig.heard[-1][1] == 4 * 48000  # the last six seconds are kept for under the greeting
            assert isinstance(rig.audio.player.room, timeline.Bed)
            await dial(rig.phone, "0")
            await until(lambda: any(t == "after_1945" for t, _ in rig.heard))
            assert rig.audio.player.room is None
            await until(lambda: rig.audio.player._loop is not None)  # dial tone again
            await dial(rig.phone, "0")  # once is enough: now it's the ordinary directory
            await until(lambda: any(t == "directory" for t, _ in rig.heard))

    asyncio.run(go())


def test_another_year_and_other_lines_from_a_call(on, memory):
    async def go():
        async with Rig(on, memory) as rig:
            await dial(rig.phone, "71945")
            await until(lambda: rig.ran() == [7])
            await dial(rig.phone, "71950")  # no such pack: the nearest answers, and Dorothy says so
            await until(lambda: rig.ran() == [7, 7])
            assert [t for t, _ in rig.heard][-3:] == ["operator", "operator", "tone"]  # and no clip on this phone
            assert rig.personas[0].name != rig.personas[1].name
            await dial(rig.phone, "4")
            await until(lambda: rig.ran() == [7, 7, 4])

    asyncio.run(go())


def test_impossible_year_is_asked_again(on, memory):
    async def go():
        async with Rig(on, memory) as rig:
            await dial(rig.phone, "71492")
            await until(lambda: len(rig.heard) >= 2)
            await asyncio.sleep(0.05)
            assert not rig.ran() and not rig.calls
            await dial(rig.phone, "1945")
            await until(lambda: rig.ran() == [7])

    asyncio.run(go())


def test_hanging_up_or_switching_during_the_broadcast(on, memory):
    closed = []

    class Slow(FakeCall):
        async def connect(self):
            if self.persona.dial == 7:
                await asyncio.Event().wait()

        async def close(self):
            closed.append(self.persona.dial)

    async def go():
        async with Rig(on, memory, Slow, card=False) as rig:  # nothing plays out, so the introduction lasts
            await dial(rig.phone, "71945")
            await until(lambda: any(t == "tone" for t, _ in rig.heard))
            await dial(rig.phone, "3")
            await until(lambda: rig.ran() == [3])
            assert closed == [7]
            await dial(rig.phone, "71945")
            await until(lambda: sum(t == "tone" for t, _ in rig.heard) == 2)
        assert closed == [7, 7] and not rig.audio.player.busy
        assert rig.ran() == [3]
        assert not [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]

    asyncio.run(go())


def test_line_that_cannot_connect_has_no_after_words(on, memory):
    from cellmate_pi.realtime import CallFailed

    class Dead(FakeCall):
        async def connect(self):
            raise CallFailed("no network")

    async def go():
        async with Rig(on, memory, Dead) as rig:
            await dial(rig.phone, "71945")
            await until(lambda: rig.audio.player._loop is not None and rig.calls)  # fast busy
            await dial(rig.phone, "0")
            await until(lambda: any(t == "directory" for t, _ in rig.heard))
            assert not any(t == "after_1945" for t, _ in rig.heard)

    asyncio.run(go())


def test_real_call_sends_the_year_and_keeps_nothing(on, memory, monkeypatch):
    """The whole path against a fake Realtime socket, gossip on: no note, no rumor."""
    from cellmate_pi.chisme_engine import ChismeStore, party_line_names

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    ws = FakeWS()

    async def connector(url, key):
        return ws

    def factory(cfg, audio, persona, memory, on_wipe):
        return RealtimeCall(cfg, audio, persona, memory, on_wipe, connector)

    def no_llm(*a, **k):
        raise AssertionError("asked for a rumor")

    async def go():
        async with Rig(on, memory, factory) as rig:
            rig.phone.directory.chisme = ChismeStore(on.path(on.memory.data_dir), party_line_names(on))
            rig.phone.chisme_llm = no_llm
            await dial(rig.phone, "71945")
            await until(lambda: any(e["type"] == "response.create" for e in ws.sent))
            call = rig.calls[0]
            call.handle({"type": "input_audio_buffer.speech_started"})
            call.handle({"type": "conversation.item.input_audio_transcription.completed", "transcript": "Hi, Ruth"})
            assert call.user_spoke and call.transcript
            await rig.phone.handle(Event.HOOK_ON)
            await until(lambda: ws.closed)
            await until(lambda: not rig.phone._background)
            assert rig.phone.directory.chisme.recent_rumors(5) == []

    asyncio.run(go())
    session = ws.sent[0]["session"]
    assert "August 14, 1945" in session["instructions"] and session["audio"]["output"]["voice"] in ("marin", "ash")
    assert memory.state.calls == 0 and memory.recent_summaries(5) == []


# ---- sound -----------------------------------------------------------------------------
def test_radio_fades_under_the_greeting(on):
    write_wav(Path(on.memory.data_dir) / "timeline/1945.wav", 10)
    line = Directory(on).timeline
    clear, bed = line.broadcast(line.packs[1945], 48000)
    assert clear[1000] > 0.2 and clear[-1] == pytest.approx(0.4 * clear[1000], rel=0.02)
    p = FakeAudio().player
    p.room = bed
    first = p.read(960)
    assert first[0] == pytest.approx(clear[-1], rel=0.05) and not p.busy  # never mistaken for speech
    for _ in range(400):
        last = p.read(960)
    assert not last.any()


@pytest.mark.parametrize("seconds", [None, 0, 61])
def test_unusable_clip_is_skipped(on, seconds):
    if seconds is not None:
        write_wav(Path(on.memory.data_dir) / "timeline/1945.wav", seconds)
    line = Directory(on).timeline
    assert line.broadcast(line.packs[1945], 48000) is None


def test_tuning_is_in_range():
    x = timeline.tuning(48000, 0.12)
    assert x.dtype == np.float32 and 2 * 48000 < len(x) < 3 * 48000 and 0.05 < np.abs(x).max() <= 1.0


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_fetch_cuts_a_playable_clip(on, tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import fetch_broadcasts as f
    finally:
        sys.path.pop(0)
    line = Directory(on).timeline
    b = line.packs[1945].broadcast
    assert f.url(b).startswith("https://archive.org/download/WWII_News_19450814") and f.url(b).endswith(".mp3")
    source = tmp_path / "in.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=440:r=44100:d=90", "-ac", "2", str(source)],
                   check=True)
    out = Path(on.memory.data_dir) / "timeline/1945.wav"
    f.fetch(str(source), b["start_s"], b["seconds"], out)
    clear, _ = line.broadcast(line.packs[1945], 48000)
    assert len(clear) == pytest.approx(20 * 48000, rel=0.02)
    with pytest.raises((ValueError, subprocess.CalledProcessError, OSError)):
        f.fetch(str(source), 500, 26, out)
    assert out.exists() and not list(out.parent.glob("*.part.wav"))
