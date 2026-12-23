"""Fixed lines, rendered offline. No microphone or network."""

import asyncio
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "assets" / "operator"


def read(path, rate, max_s):
    """A mono 16-bit WAV as float samples at ``rate``. ValueError if it's anything else or too long."""
    try:
        with wave.open(str(path), "rb") as f:
            source = f.getframerate()
            if f.getnchannels() != 1 or f.getsampwidth() != 2 or not 0 < f.getnframes() <= max_s * source:
                raise ValueError("not a short mono 16-bit WAV")
            x = np.frombuffer(f.readframes(f.getnframes()), "<i2")
            if len(x) != f.getnframes():
                raise ValueError("cut short")
    except wave.Error as e:
        raise ValueError(str(e)) from None
    return np.interp(np.arange(0, len(x), source / rate), np.arange(len(x)), x).astype("f") / 32768


def clip(name, audio, root=ROOT):
    try:
        return read(root / f"{name}.wav", audio.player.rate, 25)
    except (OSError, EOFError, ValueError):
        return audio.tones.sit()


def has(name, root=ROOT):
    return (root / f"{name}.wav").exists()


class Operator:
    def __init__(self, audio, name="directory"):
        self.audio, self.name = audio, name

    async def run(self, *, listen=False):
        self.audio.player.play(clip(self.name, self.audio), tag=self.name)
        await asyncio.wait_for(self.audio.player.drained(), 30)
        return "done"
