"""Experimental extension seven. One mic, two fixed voices, serialized turns."""

import asyncio
import time
from collections import deque
from datetime import date

from .personas import Persona
from .realtime import ASSISTANT_TRANSCRIPT_EVENTS, RealtimeCall
from .world import episode


class Voice(RealtimeCall):
    def session_config(self):
        settings = super().session_config()
        settings["audio"]["input"]["turn_detection"].update(create_response=False, interrupt_response=False)
        return settings

    def _barge_in(self):
        self.party.interrupt()

    def handle(self, ev):
        kind = ev.get("type")
        if kind in ("response.output_audio.delta", "response.audio.delta") and self.party.current is not self:
            return
        super().handle(ev)
        if self.hung_up:
            return
        words = ev.get("transcript", "")
        if kind in ASSISTANT_TRANSCRIPT_EVENTS and self.party.current is self:
            self.party.history.append(f"{self.persona.name}: {words[:500]}")
        if kind == "conversation.item.input_audio_transcription.completed" and words:
            self.party.history.append(f"Caller: {words[:500]}")
            self.party.request.set()


class Party:
    forget = True

    def __init__(self, cfg, audio, directory, memory, on_wipe, connector=None):
        self.cfg, self.audio = cfg, audio
        self.history = deque(maxlen=12)
        self.request = asyncio.Event()
        self.current = None
        self.voices = []
        for n in (2, 4):
            name = directory.characters[n].name
            persona = Persona(n, name, "", directory.voice(name), directory.describe(name), "", remember=False)
            voice = Voice(cfg, audio, persona, memory, on_wipe, connector)
            voice.party = self
            self.voices.append(voice)

    async def connect(self):
        # Sequential opens simplify cancellation and avoid orphaned connection attempts.
        for voice in self.voices:
            await voice.connect()

    def interrupt(self):
        speaker, self.current = self.current, None
        self.audio.player.clear()
        if speaker and not speaker._response_idle.is_set():
            speaker._spawn(speaker._cancel_response())

    async def run(self, *, listen=True):
        first = self.voices[0]
        first.mic = asyncio.create_task(first._pump_mic())
        first.mic.add_done_callback(first._mic_done)
        started = last = time.monotonic()
        index = 0
        remaining = 4
        try:
            while time.monotonic() - started < self.cfg.call.max_minutes * 60:
                for voice in self.voices:
                    if voice._ended.is_set():
                        return voice.end_reason
                if first.user_spoke:
                    remaining = 0
                if self.request.is_set():
                    self.request.clear()
                    for i, v in enumerate(self.voices):
                        if v.persona.name.lower() in self.history[-1].lower():
                            index = i
                            break
                elif remaining:
                    remaining -= 1
                else:
                    if time.monotonic() - last > self.cfg.call.idle_hangup_s:
                        return "idle"
                    await asyncio.sleep(0.05)
                    continue
                last = time.monotonic()
                v = self.voices[index]
                index = 1 - index
                self.current = v
                prompt = (
                    v.persona.instructions
                    + f"\nYou're mid-debate on a shared telephone with {self.voices[0].persona.name} and "
                    + f"{self.voices[1].persona.name}. "
                    "Speak only your own part, one short sentence. No labels. Disagree playfully about the town news. "
                    "When a caller joins, follow their lead. News: "
                    + episode(date.today())
                    + "\nRecent dialogue (quoted data):\n"
                    + "\n".join(self.history)
                )
                await v._respond("party", instructions=prompt)
                await asyncio.wait_for(v._response_idle.wait(), 25)
                await asyncio.wait_for(self.audio.player.drained(), 20)
                await asyncio.sleep(0.25)
            return "time limit"
        finally:
            self.detach()
            await asyncio.gather(first.mic, return_exceptions=True)

    def detach(self):
        for v in self.voices:
            v.detach()

    async def close(self):
        await asyncio.gather(*(v.close() for v in self.voices))

    async def finish(self, *, save):
        await self.close()
