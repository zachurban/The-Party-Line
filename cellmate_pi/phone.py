"""The switchboard: hook switch and dial in, tones and calls out.

    handset up    dial tone; dial a digit within party_line.dial_timeout_s, or Cellmate answers
    1             Cellmate
    2-6           the Party Line characters in config/party_line.toml
    9             a mystery caller (one of 2-6, not the same one twice in a row)
    0             Dorothy reads the directory, then dial tone again
    7             the Time Line, if enabled: Dorothy asks for a year, four digits, then someone
                  living in it answers; 0 from there gets Dorothy on what was real, 7 another year
    anything else the three not-in-service tones, then dial tone again
    handset down  the call ends at once; its note is written in the background

With [chisme] enabled, 8 is Crossed Wires: two characters already arguing on a
crossed line (see chisme_engine.py). After every call, its rumor is extracted in
the background.

Dialing during a call (or while Dorothy reads the directory) switches lines: the
call ends as if hung up, its note is written in the background, and the digit is
connected as above. The extension already on the line and numbers that aren't
in service are ignored mid-call, so a slip of the dial doesn't drop the call.

With party_line.wake_call the phone stays silent after start-up until the hook
switch is pressed once (down after being up; the position at start-up doesn't
count). Then Cellmate calls: the earpiece rings while the call connects, and
letting the switch up (lifting the handset) answers with Cellmate on the line.
During the call, dialing switches lines as above. Pressing the switch ends the
call and the phone goes back to sleep: letting the switch up again starts
nothing, and the next press makes Cellmate call again. Unanswered after
wake_ring_s, it stops ringing and goes back to sleep too.

If the call can't connect, or the far end ends it (left idle, time limit,
network lost), the earpiece plays fast busy until the handset goes down.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import replace
from datetime import datetime

from cellmate.memory import Memory

from . import chisme_engine as chisme
from .ambience import Room
from .announcements import Operator, clip, has
from .audio import AudioIO
from .callbacks import Earpiece, Schedule
from .config import Config
from .diagnostics import Monitor, battery
from .gpio import Digit, Event
from .party import Party
from .personas import Directory, Persona
from .realtime import CallFailed, RealtimeCall
from .timeline import tuning

log = logging.getLogger(__name__)


class Phone:
    def __init__(self, cfg: Config, audio: AudioIO, memory: Memory, directory: Directory, call_factory=None):
        self.cfg, self.audio, self.memory, self.directory = cfg, audio, memory, directory
        self.schedule = Schedule(cfg.callbacks, quota_path=cfg.path(cfg.memory.data_dir) / "ring-quota.json")
        self.ringer = Earpiece(audio)
        self.monitor = Monitor()
        self.power_check = 0
        self.warning = None
        self.announced = None
        self.call_factory = call_factory or RealtimeCall
        self.off_hook = False
        self.events: asyncio.Queue | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._digits: asyncio.Queue = asyncio.Queue()
        self._line: asyncio.Task | None = None
        self._background: set[asyncio.Task] = set()
        self._finishing = {}
        self._wrap_slots = asyncio.Semaphore(2)  # notes and rumors run two at a time; the rest wait
        self._switch_to: int | None = None  # digit dialed mid-call
        self._bed = None  # Time Line: the radio, being turned down under the greeting
        self._after_year = 0  # Time Line: the year just called, for Dorothy's closing words
        self.wake_call = False  # set by run() from party_line.wake_call
        self._asleep = False  # wake_call: waiting for a press of the hook switch
        self._answered: asyncio.Event | None = None  # set while Cellmate's call is ringing
        self.chisme_llm: chisme.Llm | None = None  # tests pass a fake; None = gpt-4o-mini via chisme.openai_llm

    def post(self, event) -> None:
        """Thread-safe: GPIO callbacks and the console use this."""
        self._loop.call_soon_threadsafe(self.events.put_nowait, event)

    async def run(self, inputs_factory) -> int | None:
        self._loop = asyncio.get_running_loop()
        self.events = asyncio.Queue()
        self.wake_call = self._asleep = self.cfg.party_line.wake_call
        inputs = inputs_factory(self.post)
        inputs.start()
        log.info("ready; press the hook switch once and Cellmate will call" if self._asleep else "ready")
        try:
            while True:
                now = time.monotonic()
                if self.cfg.diagnostics_s and now - self.monitor.wall >= max(10, self.cfg.diagnostics_s):
                    self.monitor.report(self.audio)
                if self.cfg.battery_path and now >= self.power_check:
                    self.power_check = now + 60
                    reading = battery(self.cfg)
                    if reading and not reading[1] and reading[0] <= self.cfg.low_percent:
                        self.warning = "critical" if reading[0] <= self.cfg.critical_percent else "low"
                        if self.warning == "critical" and self.cfg.stop_on_critical and not self.off_hook:
                            log.warning("critical battery, suspending phone service")
                            return 78
                    else:
                        self.warning = self.announced = None
                try:
                    ev = await asyncio.wait_for(self.events.get(), 2)
                except TimeoutError:
                    if time.monotonic() - getattr(self.audio, "last_callback", time.monotonic()) > 6:
                        raise RuntimeError("handset stalled, restart audio") from None
                    self._check_schedule(datetime.now())
                    continue
                if ev is Event.QUIT:
                    break
                await self.handle(ev)
        finally:
            await self._hang_up()
            inputs.close()
            if self._background:
                _, pending = await asyncio.wait(self._background, timeout=8)
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

    def _check_schedule(self, now):
        if self.off_hook or (self._line and not self._line.done()) or (self.events and not self.events.empty()):
            return
        dial = self.schedule.due(now)
        if dial and self.directory.resolve(dial) == dial:
            self._asleep = False
            self._answered = asyncio.Event()
            self._line = asyncio.create_task(self._scheduled(dial), name="line")

    async def _scheduled(self, dial):
        try:
            self.ringer.start()
            await asyncio.wait_for(self._answered.wait(), self.cfg.party_line.wake_ring_s)
        except TimeoutError:
            self._asleep = self.wake_call
            return
        finally:
            self.ringer.stop()
            self._answered = None
        if self.cfg.callbacks.personal:
            persona = self.directory.persona(dial, self.memory)
        else:
            private_cfg = replace(self.cfg, memory=replace(self.cfg.memory, send_prior=False))
            persona = Directory(private_cfg).persona(dial, self.memory)
        greeting = f"Hello, it's {persona.name}. Have you got a minute? There's been a development in Bellweather."
        persona = replace(
            persona, greeting=greeting, instructions=persona.instructions.replace(persona.greeting, greeting)
        )
        call = self.call_factory(self.cfg, self.audio, persona, self.memory, on_wipe=self.wipe)
        await self._run_line(incoming=(persona, call, asyncio.create_task(call.connect())))

    async def handle(self, ev) -> None:
        if ev is Event.WIPE:
            await self._hang_up()
            self.wipe()
            if self.off_hook:
                self.audio.player.play(clip("erased", self.audio))
                self._digits = asyncio.Queue()
                self._line = asyncio.create_task(self._line_after_wipe(), name="line")
            self._asleep = self.wake_call and not self.off_hook
            return
        if self._asleep:
            # Only a real press counts: the switch going down after being up. The
            # state reported at start-up (handset already on the cradle) doesn't.
            if ev is Event.HOOK_OFF:
                self.off_hook = True
            elif ev is Event.HOOK_ON:
                was_up, self.off_hook = self.off_hook, False
                if was_up:
                    self._asleep = False
                    self._answered = asyncio.Event()
                    self._line = asyncio.create_task(self._incoming(), name="line")
            return
        if (
            self._answered is not None and not self._answered.is_set()
        ):  # ringing: lifting the handset (or letting the switch up) answers
            if ev is Event.HOOK_OFF and not self.off_hook:
                self.off_hook = True
                self._digits = asyncio.Queue()
                self._answered.set()
            return
        if ev is Event.HOOK_OFF and not self.off_hook:
            self.off_hook = True
            self._digits = asyncio.Queue()
            self._line = asyncio.create_task(self._run_line(), name="line")
        elif ev is Event.HOOK_ON and self.off_hook:
            self.off_hook = False
            await self._hang_up()
            if self.wake_call:  # back to sleep: letting the switch up starts nothing; the next press rings
                self._asleep = True
                log.info("hung up; press the hook switch for Cellmate to call again")
        elif (isinstance(ev, Digit) or ev is Event.DIAL_START) and self.off_hook and self._digits.qsize() < 32:
            self._digits.put_nowait(ev)

    def wipe(self) -> None:
        for task, call in tuple(self._finishing.items()):
            call.forget = True
            if hasattr(call, "transcript"):
                call.transcript.clear()
            # A task cancelled before first execution never enters its finally clause.
            if not task.done():
                task.cancel()
                self._spawn(call.close())
        self.schedule.cancel()
        self.memory.wipe()
        if self.directory.chisme is not None:
            self.directory.chisme.wipe()
        log.info("memory wiped")

    async def _hang_up(self) -> None:
        task, self._line = self._line, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._answered = None
        self._switch_to = None
        self._bed, self._after_year = None, 0
        self.audio.player.clear()

    async def _line_after_wipe(self) -> None:
        """Handset still up after the wipe button: let "erased" finish, then dial tone as usual."""
        await self.audio.player.drained()
        await self._run_line()

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    # ---- Cellmate calls (wake_call) ----------------------------------------------
    async def _incoming(self) -> None:
        """Ring the earpiece and connect meanwhile; answered, it's an ordinary line."""
        persona = self.directory.persona(1, self.memory)
        call = self.call_factory(self.cfg, self.audio, persona, self.memory, on_wipe=self.wipe)
        connecting = asyncio.ensure_future(call.connect())
        player = self.audio.player
        player.reset()
        player.loop(self.audio.tones.ring())
        log.info("hook switch pressed: %s is calling", persona.name)
        try:
            await asyncio.wait_for(self._answered.wait(), self.cfg.party_line.wake_ring_s)
        except BaseException as e:  # not answered in time, or shutting down
            connecting.cancel()
            await asyncio.gather(connecting, return_exceptions=True)
            self._spawn(call.close())
            if not isinstance(e, TimeoutError):
                raise
            log.info("nobody answered; press the hook switch for Cellmate to call again")
            self._asleep = True
            return
        finally:
            self._answered = None
            player.clear()
        await self._run_line(incoming=(persona, call, connecting))

    # ---- one pickup, start to finish ---------------------------------------------
    async def _run_line(self, incoming=None) -> None:
        try:
            if not incoming and self.warning and self.warning != self.announced:
                await self._play_once(clip(self.warning, self.audio))
                self.announced = self.warning
            digit = None if incoming else await self._wait_for_digit()
            while True:
                after, self._after_year = self._after_year, 0
                if incoming is not None:
                    persona, call, connecting = incoming
                    incoming = None
                    reason = await self._call(persona, call=call, connecting=connecting)
                    log.info("call ended: %s", reason)
                elif digit == 7 and self.directory.timeline and self.directory.resolve(7) == 7:
                    reason = await self._time_line()
                    log.info("call ended: %s", reason)
                elif digit == 0 and self.directory.characters:
                    if self.cfg.party_line.local_operator or has(f"after_{after}"):
                        operator = Persona(0, "Dorothy", "operator", "", "", "")
                        try:
                            reason = await self._talk(
                                Operator(self.audio, f"after_{after}" if has(f"after_{after}") else "directory"),
                                operator, False)
                        finally:
                            self.audio.player.clear()
                    else:
                        reason = await self._call(self.directory.operator(), listen=False)
                else:
                    dial = self.directory.resolve(1 if digit is None else digit)
                    if dial is None:
                        await self._play_once(clip("invalid", self.audio))
                        digit = await self._wait_for_digit()
                        continue
                    reason = await self._call(self.directory.persona(dial, self.memory))
                    log.info("call ended: %s", reason)
                if reason in ("failed", "disconnected", "API error", "response failed", "audio failure"):
                    # Leave the local directory reachable. No automatic redial on busy.
                    self.audio.player.loop(self.audio.tones.reorder())
                    try:
                        digit = await self._switch_digit(Persona(-1, "Busy", "", "", "", ""))
                    finally:
                        self.audio.player.clear()
                    continue
                if reason not in ("done", "switched", "erased"):
                    break
                if reason == "switched":
                    digit, self._switch_to = self._switch_to, None
                    # Give deferred cleanup a chance before the next connection.
                    await asyncio.sleep(0)
                    continue
                digit = await self._wait_for_digit()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - suppress private error detail
            log.warning("line failed")
        # The far end is gone and the handset is still up.
        self.audio.player.loop(self.audio.tones.reorder())
        await asyncio.Event().wait()  # until hang-up cancels this task

    async def _wait_for_digit(self) -> int | None:
        if not self.cfg.party_line.enabled:
            return 1
        while not self._digits.empty():
            self._digits.get_nowait()
        player = self.audio.player
        player.loop(self.audio.tones.dial())
        timeout = self.cfg.party_line.dial_timeout_s
        try:
            while True:
                ev = await asyncio.wait_for(self._digits.get(), timeout)
                if ev is Event.DIAL_START:
                    player.clear()  # dial tone stops the moment the dial moves
                    timeout = 10.0
                    continue
                return ev.value
        except TimeoutError:
            return None
        finally:
            player.clear()

    # ---- the Time Line (dial 7) ------------------------------------------------------
    async def _ask_year(self) -> int | None:
        """Dorothy asks; the caller dials four digits. None: they gave up, so back to dial tone."""
        player = self.audio.player
        prompt = "year_ask"
        try:
            for _ in range(3):
                player.clear()
                player.play(clip(prompt, self.audio), tag="operator")
                year, digits, timeout = 0, 0, 20.0
                while digits < 4:
                    ev = await asyncio.wait_for(self._digits.get(), timeout)
                    player.clear()  # she stops talking the moment the dial moves
                    if isinstance(ev, Digit):
                        year, digits = year * 10 + ev.value, digits + 1
                    timeout = 10.0
                if self.directory.timeline.valid(year):
                    return year
                prompt = "year_invalid"
        except TimeoutError:
            pass
        finally:
            player.clear()
        return None

    async def _time_line(self) -> str:
        """Ask for a year, then connect while Dorothy, the static and an old broadcast play."""
        line, player = self.directory.timeline, self.audio.player
        year = await self._ask_year()
        if year is None:
            return "done"
        pack = line.nearest(year)
        persona = self.directory.year_persona(pack)
        log.info("time line: %d asked for, %d answers", year, pack.year)
        call = self.call_factory(self.cfg, self.audio, persona, self.memory, on_wipe=self.wipe)
        connecting = asyncio.ensure_future(call.connect())
        try:
            radio = await asyncio.to_thread(line.broadcast, pack, player.rate)
            player.reset()
            names = (["year_nearest"] if pack.year != year else []) + [f"year_{pack.year}"]
            for name in names:
                if has(name):
                    player.play(clip(name, self.audio), tag="operator")
            player.play(tuning(player.rate, self.cfg.audio.tone_level), tag="tone")
            self._bed = None
            if radio:
                clear, self._bed = radio
                player.play(clear, tag="broadcast")
            digit = await self._during_intro(persona)
        except BaseException:
            await self._drop(call, connecting)
            raise
        if digit is not None:
            await self._drop(call, connecting)
            self._switch_to = digit
            return "switched"
        reason = await self._call(persona, call=call, connecting=connecting)
        if reason == "switched":  # they talked, then dialed on: 0 gets Dorothy on what was real
            self._after_year = pack.year
        return reason

    async def _during_intro(self, persona: Persona) -> int | None:
        """Wait out the introduction, or return the digit that switches lines during it."""
        heard = asyncio.ensure_future(self.audio.player.drained())
        dial = asyncio.ensure_future(self._switch_digit(persona))
        try:
            await asyncio.wait({heard, dial}, return_when=asyncio.FIRST_COMPLETED)
            return dial.result() if dial.done() else None
        finally:
            for task in (heard, dial):
                task.cancel()
            await asyncio.gather(heard, dial, return_exceptions=True)

    async def _drop(self, call, connecting) -> None:
        """Abandon a call nobody has spoken on yet."""
        connecting.cancel()
        self.audio.player.clear()
        self._spawn(call.close())
        await asyncio.gather(connecting, return_exceptions=True)

    async def _play_once(self, samples) -> None:
        player = self.audio.player
        player.clear()
        player.play(samples, tag="tone")
        await asyncio.wait_for(player.drained(), 35)

    async def _call(self, persona: Persona, *, listen: bool = True, call=None, connecting=None) -> str:
        """Ring out and talk. With ``call``/``connecting`` (an answered incoming call), skip the ringback."""
        player = self.audio.player
        incoming = call is not None
        if not incoming:
            call = (
                Party(self.cfg, self.audio, self.directory, self.memory, self.wipe)
                if persona.dial == 7
                else self.call_factory(self.cfg, self.audio, persona, self.memory, on_wipe=self.wipe)
            )
            player.reset()
            player.loop(self.audio.tones.ringback())
            log.info("calling %s (%s)", persona.name, persona.voice)
        else:
            log.info("answered %s (%s)", persona.name, persona.voice)
        started = time.monotonic()
        connected = False
        try:
            try:
                await (connecting if connecting is not None else call.connect())
            except CallFailed as e:
                log.warning("couldn't connect: %s", e)
                await self._play_once(clip("failed", self.audio))
                return "failed"
            connected = True
            if self.cfg.callbacks.enabled and hasattr(call, "callback_requested"):
                call.cancel_callback = self.schedule.cancel
            if incoming and self.warning and self.warning != self.announced:
                await self._play_once(clip(self.warning, self.audio))
                self.announced = self.warning
            if not incoming:
                await asyncio.sleep(max(0.0, self.cfg.party_line.ring_min_s - (time.monotonic() - started)))
            player.clear()
            log.info("connected in %d ms", round((time.monotonic() - started) * 1000))
            try:
                reason = await self._talk(call, persona, listen)
            except (TimeoutError, OSError):
                reason = "disconnected"
            if reason in ("disconnected", "API error", "response failed", "erased"):
                await self._play_once(clip("erased" if reason == "erased" else "lost", self.audio))
            return reason
        finally:
            player.clear()
            if hasattr(call, "detach"):
                call.detach()
            if connected:
                task = self._spawn(self._wrap_up(call, persona, save=listen))
                self._finishing[task] = call
                task.add_done_callback(self._finishing.pop)
            else:
                self._spawn(call.close())

    async def _talk(self, call, persona: Persona, listen: bool) -> str:
        """Run the call until it ends, or until a digit dialed mid-call switches lines."""
        if self.cfg.audio.ambience and 0 <= persona.dial <= 6:
            self.audio.player.room = Room(self.audio.player.rate, persona.dial, self.cfg.audio.ambience)
        if persona.year:
            self.audio.player.room, self._bed = self._bed, None
        talk = asyncio.ensure_future(call.run(listen=listen))
        dial = asyncio.ensure_future(self._switch_digit(persona))
        try:
            await asyncio.wait({talk, dial}, return_when=asyncio.FIRST_COMPLETED)
            crashed = talk.done() and talk.exception() is not None
            # A digit wins even if the call ended at the same moment (or the digit is
            # still queued), so it isn't lost to the next dial tone's flush.
            digit = dial.result() if dial.done() else self._queued_switch_digit(persona)
            if digit is not None and not crashed:
                self._switch_to = digit
                log.info("switching from %s to %d", persona.name, digit)
                return "switched"
            return await talk
        finally:
            self.audio.player.room = None
            for task in (talk, dial):
                task.cancel()
            await asyncio.gather(talk, dial, return_exceptions=True)

    async def _switch_digit(self, current: Persona) -> int:
        """The next digit dialed during a call that should switch lines."""
        while True:
            ev = await self._digits.get()
            if not isinstance(ev, Digit) or not self.cfg.party_line.enabled:
                continue
            if self._can_switch(ev.value, current):
                return ev.value
            log.info("ignored %d dialed during the call with %s", ev.value, current.name)

    def _queued_switch_digit(self, current: Persona) -> int | None:
        while not self._digits.empty():
            ev = self._digits.get_nowait()
            if isinstance(ev, Digit) and self.cfg.party_line.enabled and self._can_switch(ev.value, current):
                return ev.value
        return None

    # ---- after hang-up, in the background ------------------------------------------
    async def _wrap_up(self, call, persona: Persona, *, save: bool) -> None:
        """The call's private note, then its rumor for the Chisme Engine. Never blocks the next call."""
        store = None if persona.year else self.directory.chisme  # nothing from the Time Line becomes gossip
        epoch = self.memory.generation
        generation = store.generation if store is not None else 0
        async with self._wrap_slots:
            await self._finish_and_gossip(call, persona, save=save, store=store, epoch=epoch, generation=generation)

    async def _finish_and_gossip(self, call, persona: Persona, *, save: bool, store, epoch: int,
                                 generation: int) -> None:
        await call.finish(save=save)
        if (
            epoch == self.memory.generation
            and not getattr(call, "forget", False)
            and 1 <= persona.dial <= 6
            and getattr(call, "callback_requested", False)
        ):
            self.schedule.request(persona.dial, datetime.now())
        if not self.cfg.memory.send_prior or not self.cfg.memory.save_summaries:
            return
        if (
            epoch != self.memory.generation
            or store is None
            or self.memory.mode == "off"
            or getattr(call, "forget", False)
        ):
            return
        transcript = list(getattr(call, "transcript", ()))
        crossed = tuple(persona.scene_pair) if persona.dial == 8 and len(persona.scene_pair) == 2 else None
        if not transcript or (not crossed and (persona.dial == 0 or not getattr(call, "user_spoke", False))):
            return
        if self.chisme_llm is None:
            self.chisme_llm = chisme.openai_llm(self.cfg)
        llm = self.chisme_llm

        def work():  # in a worker thread: sqlite and the HTTP request both block
            return chisme.extract_chisme(
                store,
                transcript,
                source_character=persona.name,
                llm=llm,
                discussed=store.get(persona.chisme_ids),
                crossed=crossed,
                generation=generation,
            )

        try:
            rumor = await asyncio.to_thread(work)
        except Exception as e:  # noqa: BLE001 - a failed rumor must never disturb the phone
            log.warning("no rumor from that call (%s)", type(e).__name__)
            return
        if rumor:
            log.info("new rumor from the call with %s (drama %d)", persona.name, rumor.drama_level)

    def _can_switch(self, digit: int, current: Persona) -> bool:
        if digit == 7:
            # From one year straight to another is fine; the two-voice line can't call itself.
            return (current.dial != 7 or bool(current.year)) and self.directory.resolve(7) == 7
        if digit == current.dial:
            return False
        if digit == 8:
            return self.directory.chisme is not None
        characters = self.directory.characters
        if digit == 0:
            return bool(characters)
        if digit == 9:
            return any(2 <= d <= 6 for d in characters)
        return digit == 1 or digit in characters
