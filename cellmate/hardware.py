"""Physical inputs: the hook switch, rotary dial, and wipe button.

An Intel NUC has no GPIO pins, so the phone's switches go to a Raspberry Pi
Pico (about $5) running ``firmware/pico_hook/code.py``. The Pico shows up as a
USB serial port and prints one line per event:

    HOOK OFF        handset lifted
    HOOK ON         handset replaced
    WIPE DOWN       wipe button pressed
    WIPE UP         wipe button released
    DIAL:5          dial digit 5

The hold-to-wipe timing is enforced here, in Python, so it is testable and the
firmware stays trivial.
"""

from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from dataclasses import dataclass
from enum import Enum

log = logging.getLogger(__name__)


class Event(Enum):
    HOOK_OFF = "hook_off"  # pick up
    HOOK_ON = "hook_on"  # hang up
    WIPE = "wipe"  # wipe button held long enough
    QUIT = "quit"


@dataclass(frozen=True)
class DialEvent:
    digit: int


@dataclass(frozen=True)
class DialTimeout:
    menu: threading.Event


class WipeTimer:
    """Turns WIPE DOWN / WIPE UP edges into a single WIPE after a long hold."""

    def __init__(self, hold_s: float, emit, clock=time.monotonic):
        self.hold_s, self.emit, self.clock = hold_s, emit, clock
        self._timer: threading.Timer | None = None

    def down(self):
        self.up()
        self._timer = threading.Timer(self.hold_s, lambda: self.emit(Event.WIPE))
        self._timer.daemon = True
        self._timer.start()

    def up(self):
        if self._timer:
            self._timer.cancel()
            self._timer = None


class Inputs:
    """Base: a queue of Events that the app consumes."""

    def __init__(self):
        self.events: queue.Queue[Event | DialEvent | DialTimeout] = queue.Queue()

    def emit(self, ev: Event | DialEvent):
        log.debug("event %s", ev.name if isinstance(ev, Event) else "rotary digit")
        self.events.put(ev)

    def start(self):  # pragma: no cover - overridden
        pass


def parse_line(line: str) -> str | None:
    line = line.strip().upper()
    if line in {"HOOK OFF", "HOOK ON", "WIPE DOWN", "WIPE UP"}:
        return line
    if len(line) == 6 and line.startswith("DIAL:") and line[-1] in "0123456789":
        return line
    return None


class SerialInputs(Inputs):
    def __init__(self, port: str, baud: int, wipe_hold_s: float, *, retry_hook_state: bool = False):
        super().__init__()
        self.port, self.baud = port, baud
        self.retry_hook_state = retry_hook_state
        self.wipe = WipeTimer(wipe_hold_s, self.emit)

    def handle(self, line: str) -> bool:
        """Dispatch a line and say whether it established the hook state."""
        cmd = parse_line(line)
        if cmd == "HOOK OFF":
            self.emit(Event.HOOK_OFF)
            return True
        elif cmd == "HOOK ON":
            self.emit(Event.HOOK_ON)
            return True
        elif cmd == "WIPE DOWN":
            self.wipe.down()
        elif cmd == "WIPE UP":
            self.wipe.up()
        elif cmd is not None and cmd.startswith("DIAL:"):
            self.emit(DialEvent(int(cmd[-1])))
        return False

    def start(self):
        threading.Thread(target=self._run, name="serial-inputs", daemon=True).start()

    def _run(self):
        import serial  # noqa: PLC0415  (pyserial)

        while True:
            try:
                with serial.Serial(self.port, self.baud, timeout=1) as ser:
                    log.info("hook controller connected on %s", self.port)
                    try:
                        ser.write(b"STATE?\n")  # firmware replies with current hook state
                        retries_left = 2 if self.retry_hook_state else 0
                        while True:
                            raw = ser.readline()
                            if raw and self.handle(raw.decode(errors="ignore")):
                                retries_left = 0
                            elif not raw and retries_left:
                                retries_left -= 1
                                ser.write(b"STATE?\n")
                    finally:
                        # Treat loss of the controller as a hang-up and abandon any pending wipe.
                        self.wipe.up()
                        self.emit(Event.HOOK_ON)
            except Exception as e:  # noqa: BLE001 — unplugged, rebooting, etc.
                log.warning("hook controller unavailable (%s); retrying", e)
                time.sleep(2)


class ConsoleInputs(Inputs):
    """Development stand-in: type u (pick up), h (hang up), w (wipe), q (quit)."""

    HELP = "[console] u = pick up   h = hang up   w = wipe memory   q = quit"

    def start(self):
        print(self.HELP, file=sys.stderr)
        threading.Thread(target=self._run, name="console-inputs", daemon=True).start()

    def _run(self):
        mapping = {"u": Event.HOOK_OFF, "h": Event.HOOK_ON, "w": Event.WIPE, "q": Event.QUIT}
        for line in sys.stdin:
            ev = mapping.get(line.strip().lower()[:1])
            if ev:
                self.emit(ev)
            else:
                print(self.HELP, file=sys.stderr)
        self.emit(Event.QUIT)


class AlwaysOffHook(Inputs):
    """No hook switch: behave as if the handset is permanently lifted."""

    def start(self):
        self.emit(Event.HOOK_OFF)


def make_inputs(cfg) -> Inputs:
    h = cfg.hardware
    if h.input == "serial":
        return SerialInputs(h.serial_port, h.serial_baud, h.wipe_hold_s,
                            retry_hook_state=cfg.party_line.enabled)
    if h.input == "console":
        return ConsoleInputs()
    if h.input == "always":
        return AlwaysOffHook()
    raise ValueError(f"Unknown hardware.input '{h.input}'")
