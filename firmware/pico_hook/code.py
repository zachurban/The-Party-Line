# Cellmate hook controller — CircuitPython for a Raspberry Pi Pico / Pico W.
#
# The NUC has no GPIO, so this ~$5 board reads the phone's switches and
# reports them over USB serial (it appears on the NUC as /dev/ttyACM0).
#
# Wiring (contacts connect the pin to GND; internal pull-ups are enabled):
#   GP15  <- hook switch (the pair of contacts that changes with the cradle)
#   GP14  <- wipe button (momentary, normally open)
#   GP20  <- dial off-normal (normally open)
#   GP21  <- dial pulse (normally closed)
#
# Lines sent:  HOOK OFF | HOOK ON | WIPE DOWN | WIPE UP | DIAL:<digit>
# Line accepted: STATE?   (replies with the current HOOK line)
#
# Install: flash CircuitPython onto the Pico, then copy this file to the
# CIRCUITPY drive as code.py.

import sys
import time

import board
import digitalio
import keypad
import supervisor
import usb_cdc

HOOK_PIN = board.GP15
WIPE_PIN = board.GP14
DIAL_DEBOUNCE_MS = 8
DIAL_TIMEOUT_MS = 300
DIAL_ONLY_OFF_HOOK = False

# The GP15 hook contact closes when released, which means the handset is lifted.
CONTACT_CLOSED_MEANS_OFF_HOOK = True

led = digitalio.DigitalInOut(board.LED)
led.direction = digitalio.Direction.OUTPUT

hook_closed = False


def off_hook():
    return hook_closed == CONTACT_CLOSED_MEANS_OFF_HOOK


def report_hook():
    print("HOOK OFF" if off_hook() else "HOOK ON")
    led.value = off_hook()


class DebouncedInput:
    def __init__(self, pin):
        self.pin = digitalio.DigitalInOut(pin)
        self.pin.switch_to_input(pull=digitalio.Pull.UP)
        self.level = self.raw = self.pin.value
        self.changed_ms = 0

    def update(self, now_ms):
        raw = self.pin.value
        if raw != self.raw:
            self.raw = raw
            self.changed_ms = now_ms
        elif raw != self.level and now_ms - self.changed_ms >= DIAL_DEBOUNCE_MS:
            self.level = raw
            return True
        return False


class RotaryDial:
    def __init__(self):
        self.off_normal = DebouncedInput(board.GP20)
        self.pulse = DebouncedInput(board.GP21)
        self.active = False
        self.count = 0
        self.last_pulse_ms = 0
        self.accept = False

    def update(self, now_ms):
        normal_changed = self.off_normal.update(now_ms)
        pulse_rise = self.pulse.update(now_ms) and self.pulse.level
        at_home = self.off_normal.level
        allowed = not DIAL_ONLY_OFF_HOOK or off_hook()
        if not self.active and ((normal_changed and not at_home) or pulse_rise):
            # A break can also start a digit if the off-normal contact is stuck.
            self.active = True
            self.accept = allowed
        if not self.active:
            return
        self.accept = self.accept and allowed
        if pulse_rise:
            self.count += 1
            self.last_pulse_ms = now_ms
        timed_out = self.count and now_ms - self.last_pulse_ms >= DIAL_TIMEOUT_MS
        if (normal_changed and at_home) or timed_out:
            count = self.count
            self.active = False
            self.count = 0
            if count > 10:
                return f"WARN DIAL: {count} pulses, digit discarded\n"
            if count and self.accept:
                return f"DIAL:{count % 10}\n"
        return None


# Read the initial state before keypad claims the pin.
_probe = digitalio.DigitalInOut(HOOK_PIN)
_probe.pull = digitalio.Pull.UP
hook_level = _probe.value
hook_closed = not hook_level
_probe.deinit()
keys = keypad.Keys((HOOK_PIN, WIPE_PIN), value_when_pressed=False, pull=True, interval=0.02)
report_hook()
dial = RotaryDial()
print(f"STARTUP GP15={int(hook_level)} GP20={int(dial.off_normal.level)} GP21={int(dial.pulse.level)}")
if not dial.off_normal.level or dial.pulse.level:
    print("WARN DIAL: expected GP20=1 and GP21=0 at rest. Check dial contacts and pull-ups.")

console = usb_cdc.console
console.write_timeout = 0
pending_dial_line = None
buf = ""
event = keypad.Event()
while True:
    while keys.events.get_into(event):
        if event.key_number == 0:
            hook_closed = event.pressed
            report_hook()
        else:
            print("WIPE DOWN" if event.pressed else "WIPE UP")

    if supervisor.runtime.serial_bytes_available:
        buf += sys.stdin.read(supervisor.runtime.serial_bytes_available)
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            if line.strip().upper() == "STATE?":
                report_hook()
    dial_line = dial.update(time.monotonic_ns() // 1_000_000)
    if dial_line and console.connected:
        pending_dial_line = dial_line.encode("ascii")
    # A short line fits in an empty USB buffer. Leave hook output on stdout
    # and defer dial output when the host has stopped draining the port.
    if not console.connected:
        pending_dial_line = None
    elif pending_dial_line and console.out_waiting == 0:
        console.write(pending_dial_line)
        pending_dial_line = None
    time.sleep(0.001)
