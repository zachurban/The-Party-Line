"""Hook switch, rotary dial and optional wipe button on the Pi's GPIO pins.

Every contact connects its pin to ground. The Pi's internal pull-ups hold the
pins high otherwise, so a closed contact reads low. Pin numbers are BCM GPIO
numbers (GPIO17 is physical pin 11).
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from .config import GpioCfg
from .dial import START, RotaryDecoder

log = logging.getLogger(__name__)


class Event(Enum):
    HOOK_OFF = "hook_off"      # handset lifted
    HOOK_ON = "hook_on"        # handset replaced
    DIAL_START = "dial_start"  # the dial has left home
    WIPE = "wipe"              # wipe button held long enough
    QUIT = "quit"


@dataclass(frozen=True)
class Digit:
    value: int


Emit = Callable[[object], None]


class GpioInputs:
    def __init__(self, cfg: GpioCfg, emit: Emit):
        self.cfg, self.emit = cfg, emit
        self.decoder = RotaryDecoder(cfg.dial_timeout_ms / 1000)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._devices: list = []

    def start(self) -> None:
        from gpiozero import Button, DigitalInputDevice

        c = self.cfg
        hook = DigitalInputDevice(c.hook_pin, pull_up=True, bounce_time=c.hook_debounce_ms / 1000)
        pulse = DigitalInputDevice(c.dial_pulse_pin, pull_up=True, bounce_time=c.dial_debounce_ms / 1000)
        normal = DigitalInputDevice(c.dial_off_normal_pin, pull_up=True, bounce_time=c.dial_debounce_ms / 1000)
        self._devices = [hook, pulse, normal]
        # "active" = pin pulled low = contact closed
        hook.when_activated = lambda: self._hook(True)
        hook.when_deactivated = lambda: self._hook(False)
        pulse.when_activated = lambda: self._dial(self.decoder.pulse, True)
        pulse.when_deactivated = lambda: self._dial(self.decoder.pulse, False)
        normal.when_activated = lambda: self._dial(self.decoder.off_normal, True)
        normal.when_deactivated = lambda: self._dial(self.decoder.off_normal, False)
        if c.wipe_pin >= 0:
            wipe = Button(c.wipe_pin, pull_up=True, hold_time=c.wipe_hold_s)
            wipe.when_held = lambda: self.emit(Event.WIPE)
            self._devices.append(wipe)

        log.info("GPIO: hook=GPIO%d dial pulse=GPIO%d off-normal=GPIO%d%s", c.hook_pin, c.dial_pulse_pin,
                 c.dial_off_normal_pin, f" wipe=GPIO{c.wipe_pin}" if c.wipe_pin >= 0 else "")
        if not pulse.is_active or normal.is_active:
            log.warning("Dial at rest should read pulse=closed, off-normal=open (got pulse=%s, off-normal=%s). "
                        "Check the dial wiring.", _state(pulse.is_active), _state(normal.is_active))
        self._hook(hook.is_active)  # report the starting state
        threading.Thread(target=self._poll, name="dial-timeout", daemon=True).start()

    def close(self) -> None:
        self._stop.set()
        for dev in self._devices:
            dev.close()

    def _hook(self, closed: bool) -> None:
        off_hook = closed == self.cfg.hook_closed_means_off_hook
        self.emit(Event.HOOK_OFF if off_hook else Event.HOOK_ON)

    def _dial(self, feed, closed: bool) -> None:
        with self._lock:
            self._report(feed(closed, time.monotonic()))

    def _poll(self) -> None:
        while not self._stop.wait(0.02):
            with self._lock:
                self._report(self.decoder.poll(time.monotonic()))

    def _report(self, result) -> None:
        if result == START:
            self.emit(Event.DIAL_START)
        elif isinstance(result, int):
            self.emit(Digit(result))


def _state(closed: bool) -> str:
    return "closed" if closed else "open"


class ConsoleInputs:
    """For testing without the phone: u = pick up, h = hang up, 0-9 = dial, w = wipe, q = quit."""

    HELP = "[console] u = pick up   h = hang up   0-9 = dial   w = wipe memory   q = quit"

    def __init__(self, cfg: GpioCfg, emit: Emit):
        self.emit = emit

    def start(self) -> None:
        print(self.HELP, file=sys.stderr)
        threading.Thread(target=self._run, name="console-inputs", daemon=True).start()

    def close(self) -> None:
        pass

    def _run(self) -> None:
        keys = {"u": Event.HOOK_OFF, "h": Event.HOOK_ON, "w": Event.WIPE, "q": Event.QUIT}
        for line in sys.stdin:
            key = line.strip().lower()[:1]
            if key.isdigit():
                self.emit(Digit(int(key)))
            elif key in keys:
                self.emit(keys[key])
            else:
                print(self.HELP, file=sys.stderr)
        self.emit(Event.QUIT)
