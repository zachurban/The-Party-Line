"""The phone: hook switch -> call -> listen/think/speak loop -> hang up.

States
    IDLE      handset down. Models stay loaded and warm. Mic closed.
    IN_CALL   handset up. A Conversation is live; its transcript is RAM-only.
On hang-up the call thread is aborted mid-sentence if necessary, a short
summary may be saved (memory.mode = "summaries"), and the transcript is
dropped. The wipe button works in either state.
"""

from __future__ import annotations

import logging
import queue
import random
import re
import threading
import time
from pathlib import Path

import numpy as np

from . import outside_line
from .audio import AudioIO, shape_chunk
from .config import Config
from .conversation import Conversation
from .hardware import DialEvent, DialTimeout, Event, Inputs
from .llm import LLM
from .memory import Memory
from .party_line import PartyLine
from .stt import STT, format_scores
from .timing import Thermal, TurnTimer
from .tts import TTS

log = logging.getLogger(__name__)

ERASE_COMMAND = re.compile(r"erase\s+all\s+memory[.!?,…]*", re.IGNORECASE)
ERASE_CODE_WORD = re.compile(r"taco[.!?,…]*", re.IGNORECASE)
UNASSIGNED_NUMBER = "We're sorry, the number you have dialed is not in service."
ERASE_CONFIRMATION = "Everything has been erased."


class Speaker:
    """Synthesise sentence N+1 while sentence N is playing, and queue it straight behind N.

    Each synthesized chunk has the voice's own leading/trailing silence trimmed
    to a short natural margin, then ``gap_s`` of silence goes in front of every
    chunk but the first, so sentences follow each other with one short, even
    pause and the card is never left waiting between them. ``say`` returns once
    the whole reply has been handed to the card (or on hang-up). If the voice
    fails, the reply ends there; the error is logged by type only, never words.
    """

    def __init__(self, tts: TTS, audio: AudioIO, gap_s: float = 0.03, *, wait_on_cancel: bool = False):
        self.tts, self.audio, self.gap_s = tts, audio, gap_s
        self.wait_on_cancel = wait_on_cancel
        self._synthesis = threading.Lock()

    @property
    def synthesizing(self) -> bool:
        return self._synthesis.locked()

    def say(self, sentences, timer: TurnTimer | None = None, *, cancelled=lambda: False) -> None:
        q: queue.Queue = queue.Queue(maxsize=1)
        done = object()
        stopped = threading.Event()

        def aborted() -> bool:
            return stopped.is_set() or cancelled() or self.audio.aborted

        def put(item) -> bool:
            while not aborted():
                try:
                    q.put(item, timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        def producer():
            it = iter(sentences)
            first_chunk = True
            try:
                while not aborted():
                    try:
                        s = next(it)
                    except StopIteration:
                        break
                    if timer and first_chunk:
                        timer.note(first_chunk_words=len(s.split()), first_chunk_chars=len(s))
                        first_chunk = False
                    try:
                        with self._synthesis:
                            if aborted():
                                break
                            wav = self.tts.synthesize(s)
                    except Exception as e:  # noqa: BLE001 — end the reply, keep the call going
                        log.error("speech synthesis failed (%s); ending this reply", type(e).__name__)
                        break
                    if timer:
                        timer.mark("tts_done")
                    if not put(wav):
                        break
            except Exception:
                log.exception("reply failed")
            finally:
                try:
                    close = getattr(it, "close", None)
                    if close:
                        close()
                finally:
                    put(done)

        t = threading.Thread(target=producer, name="tts", daemon=True)
        t.start()
        sr = self.tts.sample_rate
        gap = np.zeros(round(self.gap_s * sr), np.float32)
        first = None
        try:
            while True:
                try:
                    item = q.get(timeout=0.05)
                except queue.Empty:
                    if aborted():
                        return  # hang-up: don't wait for the producer
                    continue
                if item is done:
                    break
                if aborted():
                    continue
                chunk = shape_chunk(item, sr)
                if chunk.size == 0:
                    continue
                if first is not None and gap.size:
                    chunk = np.concatenate([gap, chunk])
                tok = self.audio.enqueue(chunk, sr)
                if first is None:
                    first = tok
            self.audio.drain()
            if timer and not aborted():
                timer.mark("output_drained")
        finally:
            if timer and first is not None and first.started_at is not None:
                timer.mark("audio_start", first.started_at)  # when the card first took the reply's audio
                dac_at = getattr(first, "dac_at", None)
                if dac_at is not None:
                    timer.mark("dac_start", dac_at)
            if self.wait_on_cancel:
                stopped.set()
                t.join()
        if not self.wait_on_cancel:
            t.join(timeout=1)


class Phone:
    # Summaries use the same model slot as replies. Give a quick redial the slot.
    _summary_idle_s = 5.0

    def __init__(self, cfg: Config, inputs: Inputs, audio: AudioIO, stt: STT, llm: LLM, tts: TTS, memory: Memory):
        self.cfg, self.inputs, self.audio, self.stt, self.llm, self.tts, self.memory = (
            cfg, inputs, audio, stt, llm, tts, memory)
        self.speaker = Speaker(tts, audio, cfg.tts.sentence_gap_s, wait_on_cancel=cfg.OUTSIDE_LINE_ENABLED)
        self.party_line = PartyLine(cfg) if cfg.party_line.enabled else None
        self._speakers = {digit: Speaker(voice, audio, cfg.tts.sentence_gap_s,
                                          wait_on_cancel=cfg.OUTSIDE_LINE_ENABLED)
                          for digit, voice in self.party_line.voices.items()} if self.party_line else {}
        self._off_hook = False
        self._menu: threading.Event | None = None
        self._waiting_conv: Conversation | None = None
        self._last_mystery: int | None = None
        self.thermal = Thermal()  # CPU temperature + throttle events in each turn's timing line
        open_output = getattr(audio, "open_output", None)
        if open_output:
            open_output(tts.sample_rate)  # one stream for the life of the process
        self.system_prompt = Path(cfg.path(cfg.system_prompt)).read_text(encoding="utf-8")
        self._call: threading.Thread | None = None
        self._conv: Conversation | None = None
        # Capture, STT, and audio abort/reset belong to one call at a time.
        self._call_audio = threading.Lock()
        self._boot_warming = threading.Event()
        self._idle = threading.Condition()
        self._idle_since = time.monotonic()
        self._finishing_call = False
        self._pending_finishes = 0
        self._closing = False
        self._background_ai = 0
        self._outside: outside_line.Session | None = None
        self._outside_thread: threading.Thread | None = None
        self._incoming: outside_line.Incoming | None = None
        self._ring_monitor = (outside_line.RingMonitor(inputs.events.put)
                              if self.party_line and cfg.OUTSIDE_LINE_ENABLED else None)

    # ---- event loop ----------------------------------------------------
    def warm_prompt(self) -> float:
        """Have the model server read the system prompt now, so the first call after boot doesn't
        pay for it (944 tokens is ~30 s at this CPU's prompt speed). Returns seconds taken."""
        t0 = time.monotonic()
        try:
            Conversation(self.cfg, self.llm, self.memory, self.system_prompt).prewarm()
        except Exception:  # noqa: BLE001 — an optimisation; the phone still works without it
            log.exception("prompt pre-warm failed")
        return time.monotonic() - t0

    def _run_background_ai(self, work) -> None:
        with self._idle:
            if self._outside or self._closing:
                return
            self._background_ai += 1
        try:
            work()
        finally:
            with self._idle:
                self._background_ai -= 1
                self._idle.notify_all()

    def run(self) -> None:
        self._boot_warming.set()

        def boot_warm():
            try:
                self._run_background_ai(lambda: log.info("prompt pre-warmed in %.1f s", self.warm_prompt()))
            finally:
                self._boot_warming.clear()

        log.info("warming model prompt; the first reply may be delayed until it finishes")
        threading.Thread(target=boot_warm, name="prewarm-boot", daemon=True).start()
        self.inputs.start()
        if self._ring_monitor:
            self._ring_monitor.start()
        log.info("ready (handset down)")
        while True:
            ev = self.inputs.events.get()
            if ev is Event.QUIT:
                self.close()
                return
            if ev is Event.HOOK_OFF and self._call is None:
                self.pick_up()
            elif ev is Event.HOOK_ON:
                with self._idle:
                    self._off_hook = False
                    self._idle.notify_all()
                self.hang_up()
            elif isinstance(ev, outside_line.RingChanged):
                self._update_ring(ev.incoming)
            elif isinstance(ev, outside_line.Finished):
                self._finish_outside(ev.session)
            elif ev is Event.WIPE and self._outside is None:
                self.wipe()
            elif isinstance(ev, DialEvent):
                if self._outside and self._off_hook:
                    self._outside.digit(ev.digit)
                elif self.party_line and self._off_hook:
                    self._dial(ev.digit)
            elif isinstance(ev, DialTimeout) and ev.menu is self._menu:
                conv = self._waiting_conv
                self._stop_menu(keep_prompt=True)
                self._start_call(conv or self._conversation(1), 1, prewarm=conv is None)

    @property
    def in_call(self) -> bool:
        return self._call is not None and self._call.is_alive()

    def _conversation(self, digit: int) -> Conversation:
        if digit == 1:
            return Conversation(self.cfg, self.llm, self.memory, self.system_prompt)
        character = self.party_line.directory[digit]
        return Conversation(self.cfg, self.llm, self.memory, self.party_line.prompts[digit],
                            character_id=character.memory_id, greetings=character.greetings)

    def pick_up(self) -> None:
        if self.party_line:
            if self._off_hook:
                return
            with self._idle:
                self._off_hook = True
            if self._outside:
                return
            if self._incoming:
                incoming = self._incoming
                self._update_ring(None)
                self._start_outside(incoming)
                return
            self._waiting_conv = self._conversation(1)
            if not self._boot_warming.is_set() and not self.cfg.OUTSIDE_LINE_ENABLED:
                threading.Thread(target=self._run_background_ai, args=(self._waiting_conv.prewarm,),
                                 name="prewarm-dial-tone", daemon=True).start()
            self._start_menu()
        else:
            self._start_call(self._conversation(1), 1, prewarm=not self._boot_warming.is_set())

    def _start_call(self, conv: Conversation, digit: int, *, prewarm: bool,
                    dialed_at: float | None = None) -> None:
        speaker = self._speakers.get(digit, self.speaker)
        with self._idle:
            self._conv = conv
            conv.greeting()
            self._call = threading.Thread(target=self._run_call, args=(conv, speaker, digit, dialed_at),
                                          name="call", daemon=True)
            self._call.start()
        if prewarm:
            threading.Thread(target=self._run_background_ai, args=(conv.prewarm,),
                             name="prewarm", daemon=True).start()
        log.info("call started")

    def _start_menu(self, announcement: str | None = None) -> None:
        menu = self._menu = threading.Event()

        def play_menu():
            with self._call_audio:
                if menu.is_set():
                    return
                self.audio.clear_abort()
                if menu.is_set():
                    return
                if announcement:
                    self._speakers[0].say([announcement], cancelled=menu.is_set)
                if menu.is_set():
                    return
                deadline = time.monotonic() + self.cfg.party_line.dial_timeout_s
                self.audio.tone("dial")
            if not menu.wait(max(0, deadline - time.monotonic())):
                self.inputs.events.put(DialTimeout(menu))

        threading.Thread(target=play_menu, name="dial-tone", daemon=True).start()

    def _stop_menu(self, *, keep_prompt: bool = False) -> None:
        if self._menu is not None:
            self._menu.set()
            self._menu = None
            self.audio.abort()
        if self._waiting_conv is not None:
            if not keep_prompt:
                self._waiting_conv.cancel()
            self._waiting_conv = None

    def _dial(self, digit: int) -> None:
        dialed_at = time.monotonic()
        waiting = self._waiting_conv if digit == 1 else None
        self._stop_menu(keep_prompt=waiting is not None)
        self.hang_up()
        if digit == 8:
            if self.cfg.OUTSIDE_LINE_ENABLED:
                self._start_outside()
            else:
                self._start_menu(outside_line.UNAVAILABLE)
            return
        directory = self.party_line.directory
        if digit == 9:
            choices = [key for key in directory if 2 <= key <= 6]
            alternatives = [key for key in choices if key != self._last_mystery]
            digit = random.choice(alternatives or choices) if choices else -1
            if choices:
                self._last_mystery = digit
        if digit == 1 or (digit != 0 and digit in directory):
            self._start_call(waiting or self._conversation(digit), digit, prewarm=waiting is None, dialed_at=dialed_at)
        else:
            announcement = UNASSIGNED_NUMBER if digit else self.party_line.directory_script()
            self._start_menu(announcement)

    def _update_ring(self, incoming: outside_line.Incoming | None) -> None:
        if self._off_hook or self._outside:
            incoming = None
        if incoming == self._incoming:
            return
        if self._incoming:
            outside_line.stop_ring()
        self._incoming = incoming
        if incoming:
            outside_line.start_ring()

    def _start_outside(self, incoming: outside_line.Incoming | None = None) -> None:
        session = outside_line.Session(self.cfg.outside_line, self.audio, self._speakers[0], incoming)
        with self._idle:
            self._outside = session

        def run():
            try:
                with self._idle:
                    self._idle.wait_for(lambda: self._background_ai == 0 and not self._finishing_call)
                with self._call_audio:
                    session.run()
            finally:
                self.inputs.events.put(outside_line.Finished(session))

        self._outside_thread = threading.Thread(target=run, name="outside-line", daemon=True)
        self._outside_thread.start()

    def _finish_outside(self, session: outside_line.Session) -> None:
        if session is not self._outside:
            return
        with self._idle:
            self._outside = None
            self._outside_thread = None
            self._idle.notify_all()
        if self._off_hook:
            self._start_menu()

    def hang_up(self, *, save: bool = True, expected: Conversation | None = None) -> None:
        if expected is None:
            self._stop_menu()
            if self._outside:
                self._outside.cancelled.set()
                self.audio.abort()
        with self._idle:
            call, conv = self._call, self._conv
            if call is None or (expected is not None and conv is not expected):
                return
            if conv is not None:
                conv.cancel()
            self.audio.abort()
            self._conv, self._call = None, None
            self._idle_since = time.monotonic()
            if conv and save:
                try:
                    conv.record_call()
                except OSError:
                    log.exception("could not record completed call")
                self._pending_finishes += 1
            self._idle.notify_all()
        if conv and save:
            # Summarise off the event loop so a quick re-pickup isn't blocked.
            threading.Thread(target=self._finish_call, args=(conv, call), name="summarise", daemon=True).start()
        log.info("call ended")

    def close(self) -> None:
        with self._idle:
            self._closing = True
            self._idle.notify_all()
        self.hang_up()
        self._update_ring(None)
        if self._ring_monitor:
            self._ring_monitor.close()
        if self._outside_thread:
            self._outside_thread.join()
            with self._idle:
                self._outside = None
                self._idle.notify_all()
        with self._idle:
            self._idle.wait_for(lambda: self._pending_finishes == 0)

    def _finish_call(self, conv: Conversation, call: threading.Thread) -> None:
        try:
            self._end_and_prewarm(conv, call)
        finally:
            with self._idle:
                self._pending_finishes -= 1
                self._idle.notify_all()

    def _end_and_prewarm(self, conv: Conversation, call: threading.Thread) -> None:
        # Do not block hook events while native capture or recognition is unwinding.
        call.join()
        with self._idle:
            while True:
                self._idle.wait_for(
                    lambda: not conv.memory_current or (
                        self._call is None and self._outside is None and not self._finishing_call
                        and (not self._off_hook or self._closing)
                    )
                )
                if not conv.memory_current:
                    conv.history.clear()
                    return
                remaining = self._summary_idle_s - (time.monotonic() - self._idle_since)
                if self._closing or remaining <= 0:
                    break
                self._idle.wait(timeout=remaining)
            self._finishing_call = True
        try:
            conv.end()
            with self._idle:
                warm = conv.memory_current and self._call is None and not self._off_hook and not self._closing
            if warm:
                Conversation(self.cfg, self.llm, self.memory, self.system_prompt).prewarm()
        except Exception:  # noqa: BLE001
            log.exception("could not finish the call")
        finally:
            with self._idle:
                self._finishing_call = False
                self._idle.notify_all()

    def wipe(self) -> None:
        log.warning("WIPE requested")
        self.hang_up(save=False)
        self._wipe_memory()
        if self._call_audio.acquire(blocking=False):
            try:
                self.audio.clear_abort()
                self.audio.tone("wiped")
                if not self.speaker.synthesizing:
                    self.speaker.say([ERASE_CONFIRMATION])
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._call_audio.release()

    def _wipe_memory(self, *, expected: Conversation | None = None) -> bool:
        with self._idle:
            if expected is not None and self._conv is not expected:
                return False
            self.memory.wipe()
            self._idle.notify_all()
        log.warning("memory wiped")
        return True

    # ---- one call ------------------------------------------------------
    def _run_call(self, conv: Conversation, speaker: Speaker, digit: int, dialed_at: float | None) -> None:
        with self._call_audio:
            if not conv.cancelled:
                self.audio.clear_abort()
                if conv.cancelled:
                    return
                self._call_loop(conv, speaker, digit, dialed_at)

    def _call_loop(self, conv: Conversation, speaker: Speaker, digit: int, dialed_at: float | None) -> None:
        a = self.audio
        def cancelled() -> bool:
            return conv.cancelled

        try:
            a.tone("ringback")
            greeting_timer = TurnTimer() if dialed_at is not None else None
            speaker.say([conv.opening], greeting_timer, cancelled=cancelled)
            if dialed_at is not None and greeting_timer and "audio_start" in greeting_timer.marks:
                first_audio = greeting_timer.marks.get("dac_start", greeting_timer.marks["audio_start"])
                log.info("dial to greeting ms: %d (%s)", round((first_audio - dialed_at) * 1000), conv.character_id)
            strikes = 0
            first_reply = True
            awaiting_erase_code = False
            while not conv.cancelled and not a.aborted:
                audio = a.listen()
                if audio is None or conv.cancelled or a.aborted:
                    break
                if audio.size == 0:
                    if awaiting_erase_code:
                        awaiting_erase_code = False
                        speaker.say(["Memory erase canceled."], cancelled=cancelled)
                        continue
                    strikes += 1
                    speaker.say([conv.no_speech_prompt(strikes)], cancelled=cancelled)
                    continue
                timer = TurnTimer()
                if self.party_line:
                    timer.note(extension=digit, first_reply=int(first_reply))
                speech_end, endpoint = getattr(a, "speech_end", None), getattr(a, "endpoint", None)
                if speech_end and endpoint:
                    timer.mark("speech_end", speech_end)
                    timer.mark("endpoint", endpoint)
                    decided = getattr(a, "endpoint_decided", None)
                    if decided is not None:
                        timer.mark("endpoint_decided", decided)
                text = self.stt.transcribe(audio, self.cfg.audio.sample_rate)
                if conv.cancelled:
                    break
                timer.mark("stt_done")
                if not text:
                    # Reason, duration and scores only, never words.
                    log.info("turn dropped: %s (%.2f s of audio, stt %d ms; %s)",
                             getattr(self.stt, "last_drop", None) or "empty transcript",
                             audio.size / self.cfg.audio.sample_rate, timer.stages_ms().get("stt", -1),
                             format_scores(getattr(self.stt, "last_scores", None)))
                    continue
                strikes = 0
                if awaiting_erase_code:
                    awaiting_erase_code = False
                    if ERASE_CODE_WORD.fullmatch(text.strip()):
                        if self._wipe_memory(expected=conv):
                            conv.history.clear()
                            conv.running_summary = None
                            try:
                                speaker.say([ERASE_CONFIRMATION], cancelled=cancelled)
                            finally:
                                self.hang_up(save=False, expected=conv)
                        return
                    speaker.say(["Memory erase canceled."], cancelled=cancelled)
                    continue
                if ERASE_COMMAND.fullmatch(text.strip()):
                    awaiting_erase_code = True
                    speaker.say(["Say the code word to confirm erasing all memory."], cancelled=cancelled)
                    continue
                conv.timer = timer
                speaker.say(conv.respond(text), timer, cancelled=cancelled)
                first_reply = False
                conv.timer = None
                if conv.ended_by_voice:
                    self.hang_up(expected=conv)
                    return
                if not conv.cancelled and not a.aborted:
                    # Read the reply into the model's cache while the person is talking.
                    threading.Thread(target=self._run_background_ai, args=(conv.maintain,),
                                     name="preread", daemon=True).start()
                self.thermal.note(timer)
                if "audio_start" not in timer.marks:
                    timer.note(cancelled=int(conv.cancelled), no_audio=1)
                timer.log()
        except Exception:  # noqa: BLE001 — never crash the phone
            log.exception("call loop error")
            if not conv.cancelled and not a.aborted:
                try:
                    speaker.say(["Something went wrong on my end. Please hang up and try again."],
                                     cancelled=cancelled)
                except Exception:  # noqa: BLE001
                    pass
