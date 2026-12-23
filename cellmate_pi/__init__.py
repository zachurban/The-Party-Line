"""Cellmate on a Raspberry Pi Zero 2 W inside the phone, talking through the OpenAI Realtime API.

The Pi reads the hook switch and rotary dial straight from its GPIO pins (no Pico),
plays dial tone and ringback itself, and streams the handset audio to the Realtime
API for each call. Caller memory and the safety screen for saved notes are shared
with the NUC build (``cellmate.memory`` and ``cellmate.safety``).
"""

__version__ = "0.1.0"
