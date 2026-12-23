"""Fixed lines, rendered offline. No microphone or network."""

import asyncio
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "assets" / "operator"


def clip(name, audio, root=ROOT):
    try:
        with wave.open(str(root / f"{name}.wav"), "rb") as f:
            rate = f.getframerate()
            if f.getnchannels() != 1 or f.getsampwidth() != 2 or not 0 < f.getnframes() <= 25 * rate:
                raise ValueError
            x = np.frombuffer(f.readframes(f.getnframes()), "<i2")
            if len(x) != f.getnframes():
                raise ValueError
            return np.interp(np.arange(0, len(x), rate / audio.player.rate), np.arange(len(x)), x).astype("f") / 32768
    except (OSError, EOFError, ValueError, wave.Error):
        return audio.tones.sit()


class Operator:
    def __init__(self, audio):
        self.audio = audio

    async def run(self, *, listen=False):
        self.audio.player.play(clip("directory", self.audio), tag="directory")
        await asyncio.wait_for(self.audio.player.drained(), 30)
        return "done"
