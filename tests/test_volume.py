# ruff: noqa: F811
"""Voice volume: "volume up" / "volume down" step the handset's own mixer. No real hardware is touched."""

import asyncio
import json
import re

import pytest
from test_pi import FakeAudio, FakeCall, cfg, make_call, memory  # noqa: F401

from cellmate_pi import volume
from cellmate_pi.config import ConfigError, load
from cellmate_pi.personas import Directory

CARDS = (" 0 [Phone          ]: USB-Audio - Native Union POP Phone\n"
         "                      Native Union POP Phone at usb-3f980000.usb-1, full speed\n"
         " 1 [vc4hdmi        ]: vc4-hdmi - vc4-hdmi\n")


class FakeMixer:
    """Stands in for `amixer -c N sget|sset PCM`, with the POP Phone's dB range."""

    def __init__(self, db=-12.0):
        self.db, self.calls = db, []

    def __call__(self, argv, **kw):
        self.calls.append(argv)
        assert argv[:3] == ["amixer", "-c", "0"] and argv[4] == "PCM"
        if argv[3] == "sset":
            self.db = min(-0.94, max(-28.37, float(re.match(r"(-?[\d.]+)dB", argv[-1]).group(1))))
        out = f"  Front Left: Playback 88 [60%] [{self.db:.2f}dB] [on]\n"
        return type("Done", (), {"stdout": out})()


@pytest.fixture
def cards(tmp_path):
    p = tmp_path / "cards"
    p.write_text(CARDS)
    return p


@pytest.mark.parametrize("text,want", [
    ("Volume up.", 1), ("volume down", -1), ("Turn the volume up, please.", 1), ("Please volume down!", -1),
    ("Louder!", 1), ("Quieter.", -1), ("softer please", -1),
    ("Turn the TV volume up.", 0), ("I said volume up earlier", 0), ("louder than a train", 0), ("", 0),
])
def test_command_is_the_whole_utterance(text, want):
    assert volume.command(text) == want


def test_steps_clamp_and_persist(cfg, tmp_path, cards):
    mixer = FakeMixer(-12.0)
    v = volume.Volume(cfg.audio, tmp_path, run=mixer, cards=cards)
    assert v.available and v.card == "0"
    assert v.step(1) == (-9.0, False)
    assert json.loads((tmp_path / volume.STATE_FILE).read_text()) == {"db": -9.0}
    for _ in range(5):
        level, at_limit = v.step(1)
    assert level == cfg.audio.volume_max_db and at_limit  # stops at the top, says so
    mixer.db = cfg.audio.volume_min_db
    assert v.step(-1) == (cfg.audio.volume_min_db, True)


def test_saved_level_comes_back_at_start_up(cfg, tmp_path, cards):
    (tmp_path / volume.STATE_FILE).write_text(json.dumps({"db": -6.0}))
    mixer = FakeMixer(-20.0)
    volume.Volume(cfg.audio, tmp_path, run=mixer, cards=cards).apply_saved()
    assert mixer.db == -6.0
    (tmp_path / volume.STATE_FILE).write_text("not json")
    volume.Volume(cfg.audio, tmp_path, run=mixer, cards=cards).apply_saved()  # ignored, no crash
    assert mixer.db == -6.0


def test_no_handset_or_turned_off_means_no_voice_volume(cfg, tmp_path):
    other = tmp_path / "cards"
    other.write_text(" 1 [vc4hdmi        ]: vc4-hdmi - vc4-hdmi\n")
    assert not volume.Volume(cfg.audio, tmp_path, run=FakeMixer(), cards=other).available
    cfg.audio.volume_control = ""
    assert volume.open_volume(cfg.audio, tmp_path) is None


def test_bad_volume_settings_are_a_config_error(tmp_path):
    p = tmp_path / "pi.toml"
    p.write_text('[audio]\nvolume_min_db = -1.0\nvolume_max_db = -10.0\n')
    with pytest.raises(ConfigError):
        load(p)


class StepRecorder:
    def __init__(self, at_limit=False):
        self.steps, self.at_limit = [], at_limit

    def step(self, direction):
        self.steps.append(direction)
        return -9.0, self.at_limit


def test_saying_volume_up_on_a_call_beeps_and_drops_the_reply(cfg, memory, monkeypatch):
    async def go():
        call, ws = make_call(cfg, memory, monkeypatch)
        await call.connect()
        call.audio.volume = StepRecorder()
        said = {"type": "conversation.item.input_audio_transcription.completed", "item_id": "v1",
                "transcript": "Volume up."}
        call.handle({"type": "input_audio_buffer.committed", "item_id": "v1"})
        call.handle(said)
        await asyncio.sleep(0.05)
        assert call.audio.volume.steps == [1]
        assert call.audio.player.busy  # the beep, at the new level
        call.audio.player.clear()
        call.handle({"type": "response.created", "response": {}})  # the API's own answer to "volume up"
        call.handle({"type": "response.output_audio.delta", "item_id": "r1", "delta": "AAAA"})
        await asyncio.sleep(0.02)
        assert not call.audio.player.busy and any(e["type"] == "response.cancel" for e in ws.sent)
        call.handle({"type": "response.created", "response": {"metadata": {"purpose": "line"}}})  # ours: kept
        assert not call._dropping_reply
        call._quiet_until = 0  # later on, ordinary replies play again
        call.handle({"type": "response.created", "response": {}})
        assert not call._dropping_reply
        call.handle({"type": "conversation.item.input_audio_transcription.completed", "item_id": "v2",
                     "transcript": "Turn the TV volume up."})
        await asyncio.sleep(0.02)
        assert call.audio.volume.steps == [1]  # not a command
        await call.close()

    asyncio.run(go())


def test_without_a_mixer_volume_words_are_just_words(cfg, memory, monkeypatch):
    async def go():
        call, _ = make_call(cfg, memory, monkeypatch)
        await call.connect()
        call.handle({"type": "conversation.item.input_audio_transcription.completed", "item_id": "v1",
                     "transcript": "Volume up."})
        await asyncio.sleep(0.02)
        assert call._quiet_until == 0.0
        await call.close()

    asyncio.run(go())


def test_characters_know_the_phone_handles_volume(cfg, memory):
    d = Directory(cfg)
    for dial in (1, 2):
        assert "volume up" in d.persona(dial, memory).instructions
