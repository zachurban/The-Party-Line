"""Original procedural one-shots, distributed under the repository license."""

import random

import numpy as np

# relay, pendulum, china, whistle, bar glass, studio switch, page
SOUNDS = [(700, 0.06), (490, 0.08), (1810, 0.45), (1240, 0.38), (990, 0.5), (280, 0.09), (0, 0.48)]


class Room:
    def __init__(self, rate, dial, level):
        self.rate = rate
        hz, seconds = SOUNDS[dial]
        t = np.arange(int(rate * seconds)) / rate
        shape = np.sin(np.pi * t / seconds) ** 2
        x = (
            np.sin(2 * np.pi * hz * t) + 0.35 * np.sin(2 * np.pi * hz * 1.98 * t)
            if hz
            else np.random.default_rng().normal(size=len(t)) * 0.35
        )
        self.sample = (min(0.035, max(0, level)) * shape * x).astype("f")
        self.offset = -int(rate * random.uniform(1, 4))

    def mix(self, out):
        if self.offset >= 0:
            part = self.sample[self.offset : self.offset + len(out)]
            out[: len(part)] += part
            np.clip(out, -1, 1, out=out)
        self.offset += len(out)
        if self.offset >= len(self.sample):
            self.offset = -int(self.rate * random.uniform(12, 45))
