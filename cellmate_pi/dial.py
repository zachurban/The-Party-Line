"""Rotary dial decoding, kept free of GPIO so it can be tested anywhere.

A rotary dial has two contacts:

- the *pulse* contact is closed at rest and opens once per pulse as the dial
  returns (one break for 1, ten for 0);
- the *off-normal* contact closes as soon as the dial leaves its rest position
  and opens again when it gets home.

A digit ends when off-normal opens, or ``timeout_s`` after the last pulse if the
off-normal contact is not wired or sticks.
"""

from __future__ import annotations

START = "start"  # the dial has left home: stop the dial tone


class RotaryDecoder:
    def __init__(self, timeout_s: float = 0.3):
        self.timeout_s = timeout_s
        self.active = False
        self.count = 0
        self.last_pulse = 0.0

    def _begin(self, t: float) -> bool:
        if self.active:
            return False
        self.active, self.count, self.last_pulse = True, 0, t
        return True

    def _finish(self) -> int | None:
        count, self.active, self.count = self.count, False, 0
        return count % 10 if 1 <= count <= 10 else None

    def off_normal(self, closed: bool, t: float) -> int | str | None:
        if closed:
            return START if self._begin(t) else None
        return self._finish() if self.active else None

    def pulse(self, closed: bool, t: float) -> str | None:
        if closed:
            return None
        started = self._begin(t)
        self.count += 1
        self.last_pulse = t
        return START if started else None

    def poll(self, t: float) -> int | None:
        if self.active and self.count and t - self.last_pulse >= self.timeout_s:
            return self._finish()
        return None
