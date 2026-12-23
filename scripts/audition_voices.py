"""Audition voices through the configured handset (audio.output_device), never another device.

Plays the same short conversational reply in Piper (reference) and each Kokoro voice,
announcing each one first, at matched loudness. Then plays a chosen voice at several
speeds. Interactive: Enter = next, r = replay, a number = jump to that entry, q = quit.

    .venv/bin/python scripts/audition_voices.py                       # all voices, then speeds
    .venv/bin/python scripts/audition_voices.py --party-line
    .venv/bin/python scripts/audition_voices.py --voices af_heart,am_michael
    .venv/bin/python scripts/audition_voices.py --speeds-only af_heart
    .venv/bin/python scripts/audition_voices.py --compare-models af_heart   # FP32 vs INT8
    .venv/bin/python scripts/audition_voices.py --male --speeds 0.92,0.95 --no-piper   # each male voice at each speed

Nothing is recorded or saved.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cellmate.audio import AudioIO
from cellmate.config import load_config
from cellmate.conversation import Conversation
from cellmate.party_line import PartyLine
from cellmate.tts import KokoroTTS, PiperTTS, make_tts

REPLY = ("Oh, that sounds like a long day. It makes sense that your back is sore after all that. "
         "Maybe let yourself rest for a bit tonight. What would help you unwind right now?")
VOICES = ["af_heart", "af_bella", "af_nicole", "af_sarah", "am_michael", "am_adam", "am_fenrir"]
SPEEDS = [0.90, 0.95, 1.00, 1.05]
PERSONA_REPLY = ("Good heavens, a lawnmower fire? I'm glad you're all right. Those old engines can run hot as a "
                 "skillet in July. Did you manage to put it out quick?")


def spoken_speed(s: float) -> str:
    """0.92 -> "point nine two", 1.0 -> "one point oh", 1.05 -> "one point oh five"."""
    whole, frac = f"{s:.2f}".split(".")
    names = ["oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    digits = " ".join(names[int(d)] for d in frac.rstrip("0") or "0")
    return f"{'one point' if whole == '1' else 'point'} {digits}" if whole in ("0", "1") else str(s)
TARGET_RMS_DB = -20.0  # loudness of the voiced part, matched across voices


def spoken_name(voice: str) -> str:
    accent, name = voice.split("_", 1)
    return f"{name.capitalize()}, {'American female' if accent == 'af' else 'American male' if accent == 'am' else accent}."


def match_loudness(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, np.float32)
    if y.size == 0:
        return y
    frame = 480
    rms = np.array([np.sqrt(np.mean(y[i:i + frame] ** 2)) for i in range(0, len(y) - frame + 1, frame)] or [0.0])
    voiced = rms[rms > np.max(rms) * 0.1]
    level = float(np.sqrt(np.mean(voiced ** 2))) if voiced.size else 1e-6
    gain = 10 ** (TARGET_RMS_DB / 20) / max(level, 1e-6)
    gain = min(gain, 0.95 / max(float(np.abs(y).max()), 1e-6))  # never clip
    return y * gain


class Stage:
    def __init__(self, cfg):
        self.cfg = cfg
        self.audio = AudioIO(cfg)
        self.rate = None

    def play(self, y: np.ndarray, sr: int) -> None:
        if self.rate is None:
            self.audio.open_output(sr)
            self.rate = sr
        self.audio.play(match_loudness(y), sr)
        self.audio.play(np.zeros(int(0.4 * sr), np.float32), sr)


def kokoro(cfg, model: str | None = None, voice: str = "af_heart", speed: float = 1.0) -> KokoroTTS:
    t = cfg.tts
    return KokoroTTS(str(cfg.path(model or t.kokoro_model)), str(cfg.path(t.kokoro_voices)), voice, speed,
                     t.onnx_intra_op_threads, t.onnx_inter_op_threads, t.onnx_allow_spinning)


def run_menu(stage: Stage, entries: list[tuple[str, callable]]) -> None:
    """entries: (label, make_audio -> (y, sr)). Plays each in turn; replay/jump/quit on demand."""
    cache: dict[int, tuple[np.ndarray, int]] = {}
    i = 0
    while 0 <= i < len(entries):
        label, make = entries[i]
        if i not in cache:
            cache[i] = make()
        print(f"\n[{i + 1}/{len(entries)}] {label}", flush=True)
        stage.play(*cache[i])
        ans = input("  Enter = next, r = replay, number = jump, q = quit: ").strip().lower()
        if ans == "q":
            return
        if ans == "r":
            continue
        if ans.isdigit() and 1 <= int(ans) <= len(entries):
            i = int(ans) - 1
            continue
        i += 1
    print("\nEnd of list. Replay any entry by number, or q to finish.")
    while (ans := input("  number or q: ").strip().lower()) != "q":
        if ans.isdigit() and 1 <= int(ans) <= len(entries):
            print(f"  {entries[int(ans) - 1][0]}")
            stage.play(*cache[int(ans) - 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voices", default=",".join(VOICES))
    ap.add_argument("--speeds-only", metavar="VOICE")
    ap.add_argument("--compare-models", metavar="VOICE", help="FP32 vs INT8 for one voice")
    ap.add_argument("--text", default=REPLY)
    ap.add_argument("--male", action="store_true", help="every American male voice in the voices file")
    ap.add_argument("--speeds", default="", help="play each voice at each of these speeds, e.g. 0.92,0.95")
    ap.add_argument("--no-piper", action="store_true", help="skip the Piper reference")
    ap.add_argument("--party-line", action="store_true", help="play the directory and character greetings")
    a = ap.parse_args()
    cfg = load_config(ROOT / "config" / "cellmate.toml")
    dev = cfg.audio.output_device
    print(f"Output device: audio.output_device = {dev!r} (the handset). Nothing is recorded.")
    stage = Stage(cfg)
    if a.party_line:
        party = PartyLine(cfg)
        samples = [(0, party.directory[0].name, party.voices[0], (party.directory_script(),)),
                   (1, cfg.persona_name, make_tts(cfg),
                    (cfg.opening_line.strip() or Conversation.FIRST_GREETING, *Conversation.GREETINGS[:2]))]
        samples.extend((digit, character.name, party.voices[digit], character.greetings)
                       for digit, character in sorted(party.directory.items()) if digit)
        entries = []
        for digit, name, voice, lines in samples:
            for number, text in enumerate(lines, 1):
                def make_audio(voice=voice, text=text):
                    return voice.synthesize(text), voice.sample_rate

                entries.append((f"{name} ({digit}), greeting {number}", make_audio))
        run_menu(stage, entries)
        return 0
    base = kokoro(cfg)
    available = set(base.voices)

    if a.compare_models:
        v = a.compare_models
        int8 = str(Path(cfg.tts.kokoro_model).with_name("kokoro-v1.0.int8.onnx"))
        models = {"F P thirty two": kokoro(cfg, None, v), "Int eight": kokoro(cfg, int8, v)}
        entries = [(f"{v}, {name}", (lambda k=k, n=name: (
            np.concatenate([k.synthesize(f"{n} model."), np.zeros(4800, np.float32),
                            k.synthesize(a.text)]), 24000)))
                   for name, k in models.items()]
        run_menu(stage, entries)
        return 0

    if a.male:
        a.voices = ",".join(sorted(v for v in available if v.startswith("am_")))
        if a.text == REPLY:
            a.text = PERSONA_REPLY
    if not a.speeds_only:
        voices = [v.strip() for v in a.voices.split(",") if v.strip()]
        missing = [v for v in voices if v not in available]
        if missing:
            print(f"Not in the voices file, skipped: {', '.join(missing)}")
        voices = [v for v in voices if v in available]
        entries = []
        if not a.no_piper:
            piper = PiperTTS(str(cfg.path(cfg.tts.voice)), cfg.tts.length_scale)
            entries.append(("Piper, Lessac medium (reference)", lambda: (
                np.concatenate([piper.synthesize("Piper, Lessac."), np.zeros(4410, np.float32),
                                piper.synthesize(a.text)]), piper.sample_rate)))
        speeds = [float(x) for x in a.speeds.split(",") if x.strip()] or [1.0]
        for v in voices:
            for sp in speeds:
                def make(v=v, sp=sp):
                    k = base
                    k.voice, k.speed = v, sp
                    intro = spoken_name(v) + (f" Speed {spoken_speed(sp)}." if len(speeds) > 1 or sp != 1.0 else "")
                    return np.concatenate([k.synthesize(intro), np.zeros(4800, np.float32),
                                           k.synthesize(a.text)]), k.sample_rate
                entries.append((f"Kokoro {v} at speed {sp:.2f}", make))
        run_menu(stage, entries)
        if a.speeds:
            print("\nTell Claude your pick (voice and speed), or set tts.kokoro_voice / tts.kokoro_speed.")
            return 0
        choice = input("\nWhich Kokoro voice should I play at different speeds? (name, or Enter to stop) ").strip()
        if not choice:
            return 0
        a.speeds_only = choice
    v = a.speeds_only
    if v not in available:
        print(f"{v} is not in the voices file. Available: {', '.join(sorted(available))}")
        return 1
    words = {0.90: "zero point nine", 0.95: "zero point nine five", 1.00: "one point oh", 1.05: "one point oh five"}
    entries = []
    for s in SPEEDS:
        def make(s=s):
            k = base
            k.voice, k.speed = v, s
            return np.concatenate([k.synthesize(f"Speed {words.get(s, s)}."), np.zeros(4800, np.float32),
                                   k.synthesize(a.text)]), k.sample_rate
        entries.append((f"{v} at speed {s:.2f}", make))
    run_menu(stage, entries)
    print("\nTell Claude (or set in config/cellmate.toml): tts.kokoro_voice and tts.kokoro_speed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
