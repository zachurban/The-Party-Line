"""One telephone call over the OpenAI Realtime API (WebSocket, 24 kHz mono PCM16 both ways).

Life of a call
    connect()   open the socket, send the persona and voice, wait for session.updated
    run()       speak the greeting, stream the mic, play replies, until the far end ends it
    finish()    after hang-up: count the call, ask the same session for a short private
                note (an out-of-band, text-only response), save it, close the socket

A persona without a greeting (Crossed Wires, dial 8) opens with a model-led
response right after connecting and, while the caller stays silent, keeps going
for up to persona.scene_turns more responses. A persona with an aside (Dorothy
with gossip) says it after the scripted greeting.

The words of the call are kept in ``transcript`` in RAM only, for the Chisme
Engine at hang-up (capped at MAX_TRANSCRIPT_CHARS). Words are never logged. Only
event types, sizes and error messages are.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import re
import time
from collections.abc import Callable
from datetime import datetime

import numpy as np

from cellmate.memory import Memory
from cellmate.safety import Level, output_is_unsafe, screen

from . import volume as handset_volume
from .audio import AudioIO, Downsampler, Upsampler, float_to_pcm16, pcm16_to_float
from .config import Config
from .diagnostics import metrics
from .personas import Persona

log = logging.getLogger(__name__)

ERASE_COMMAND = re.compile(r"\s*erase\s+all\s+memory[.!?,…]*\s*", re.IGNORECASE)
ERASE_CODE_WORD = re.compile(r"\s*taco[.!?,…]*\s*", re.IGNORECASE)
ERASE_CONFIRMATION = "Everything has been erased."
FORGET = re.compile(
    r"\b(?:forget (?:this|that|today|this (?:call|conversation)|what i (?:just )?said|everything i (?:just )?said)"
    r"|dont (?:remember|save|keep) (?:this|that|any of this)|off the record)\b",
    re.IGNORECASE,
)

SUMMARY_PROMPT = """\
You write private memory notes for a voice companion device. Look back over this
phone call and reply in exactly this format, as text:

SUMMARY: <two or three plain sentences: what the person talked about, how they
seemed, anything they said they would try. No quotes. No diagnosis.>
NOTES:
- <a durable fact the person stated about themselves, e.g. "Prefers to be called Sam."; omit the NOTES lines if none>

Rules: never record details of self-harm methods, never record other people's
private details beyond first names, never invent anything.
"""


MAX_TRANSCRIPT_CHARS = 8000
ASSISTANT_TRANSCRIPT_EVENTS = ("response.output_audio_transcript.done", "response.audio_transcript.done")


FATAL_ERRORS = {"session_expired", "invalid_api_key", "insufficient_quota", "session_not_found"}


class CallFailed(Exception):
    pass


def parse_summary(raw: str) -> tuple[str, list[str]]:
    """SUMMARY/NOTES text -> (summary, notes), screened like the NUC build's notes."""
    summary, notes, in_notes = "", [], False
    for line in (raw or "").splitlines():
        line = line.strip()
        if line.upper().startswith("SUMMARY:"):
            summary, in_notes = line.split(":", 1)[1].strip(), False
        elif line.upper().startswith("NOTES:"):
            in_notes = True
            rest = line.split(":", 1)[1].strip()
            if rest and rest.lower() not in {"none", "-"}:
                notes.append(rest.lstrip("- ").strip())
        elif in_notes and line.startswith("-"):
            note = line.lstrip("- ").strip()
            if note and note.lower() != "none":
                notes.append(note)
        elif not summary and line and not in_notes:
            summary = line
    if summary and (output_is_unsafe(summary) or screen(summary).level == Level.METHOD):
        summary = "A difficult conversation."
    notes = [n for n in notes if not output_is_unsafe(n) and screen(n).level < Level.CRISIS]
    return summary, notes[:3]


def response_text(response: dict) -> str:
    parts = []
    for item in response.get("output") or []:
        for part in item.get("content") or []:
            text = part.get("text") or part.get("transcript")
            if text:
                parts.append(text)
    return "\n".join(parts)


class RealtimeCall:
    def __init__(
        self,
        cfg: Config,
        audio: AudioIO,
        persona: Persona,
        memory: Memory,
        on_wipe: Callable[[], None] = lambda: None,
        connector=None,
    ):
        self.cfg, self.audio, self.persona, self.memory, self.on_wipe = cfg, audio, persona, memory, on_wipe
        self._connector = connector  # tests pass a fake; None = websockets
        self.started = datetime.now()
        self.forget = False
        self.pending = set()
        self.settled = asyncio.Event()
        self.settled.set()
        self.mic = None
        self.sent_audio = False
        self.opened = time.monotonic()
        self.first = True
        self.turn_end = None
        self.callback_requested = False
        self.cancel_callback = lambda: None
        self.user_spoke = False
        self.hung_up = False
        self.end_reason: str | None = None
        self._ws = None
        self._receiver: asyncio.Task | None = None
        self._send_lock = asyncio.Lock()
        self._session_ready = asyncio.Event()
        self._response_idle = asyncio.Event()
        self._response_idle.set()
        self._greeting_done = asyncio.Event()
        self._ended = asyncio.Event()
        self._summary: asyncio.Future | None = None
        self._awaiting_code = False
        self._activity = time.monotonic()
        self._up = Upsampler(audio.factor)
        self._closing = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()
        self.transcript: list[tuple[str, str]] = []  # (speaker, words), RAM only, for the Chisme Engine
        self._transcript_chars = 0
        self._scene_turns = 0
        self._aside_done = asyncio.Event()
        self._dropping_reply = False  # the playback queue overflowed during this reply
        self._quiet_until = 0.0  # after a volume command: the automatic reply to it is dropped until then

    # ---- setup ---------------------------------------------------------------
    def session_config(self) -> dict:
        o = self.cfg.openai
        if o.turn_detection == "semantic_vad":
            turn = {"type": "semantic_vad", "eagerness": o.eagerness}
        else:
            turn = {"type": "server_vad", "silence_duration_ms": o.silence_duration_ms}
        audio_in: dict = {"format": {"type": "audio/pcm", "rate": 24000}, "turn_detection": turn}
        if o.noise_reduction:
            audio_in["noise_reduction"] = {"type": o.noise_reduction}
        if o.transcribe_model:
            audio_in["transcription"] = {"model": o.transcribe_model}
        return {
            "type": "realtime",
            "instructions": self.persona.instructions,
            "output_modalities": ["audio"],
            "audio": {
                "input": audio_in,
                "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": self.persona.voice},
            },
        }

    async def connect(self) -> None:
        if not self.cfg.api_key:
            raise CallFailed(f"{self.cfg.openai.api_key_env} is not set")
        self.opened = time.monotonic()
        for attempt in range(2):
            metrics["attempts"] += 1
            metrics["retries"] += attempt
            try:
                # Backstop only: _connect gives the socket open and the session confirmation their own timeouts.
                async with asyncio.timeout(2 * self.cfg.openai.connect_timeout_s + 1):
                    await self._connect()
                    metrics["sessions"] += 1
                    metrics["connect_ms"] = round((time.monotonic() - self.opened) * 1000)
                    return
            except (CallFailed, TimeoutError, OSError) as exc:
                metrics["failed"] += 1
                cause = exc.__cause__ or exc
                status = getattr(getattr(cause, "response", None), "status_code", 0)
                transient = isinstance(cause, (TimeoutError, OSError)) or status in (502, 503, 504)
                if attempt or not transient or self._receiver:
                    raise CallFailed("line unavailable") from None
                await asyncio.sleep(0.5)

    async def _connect(self) -> None:
        key = self.cfg.api_key
        if not key:
            raise CallFailed(f"{self.cfg.openai.api_key_env} is not set")
        o = self.cfg.openai
        url = f"{o.url}?model={o.model}"
        try:
            if self._connector is None:
                from websockets.asyncio.client import connect

                self._ws = await asyncio.wait_for(
                    connect(
                        url,
                        additional_headers={"Authorization": f"Bearer {key}"},
                        max_size=2**22,
                        close_timeout=2,
                        open_timeout=None,
                    ),
                    o.connect_timeout_s,
                )
            else:
                self._ws = await self._connector(url, key)
        except Exception as e:
            raise CallFailed(f"couldn't reach the Realtime API ({type(e).__name__})") from e
        self._receiver = asyncio.create_task(self._receive(), name="realtime-receive")
        await self._send({"type": "session.update", "session": self.session_config()})
        try:
            await asyncio.wait_for(self._session_ready.wait(), o.connect_timeout_s)
        except TimeoutError:
            await self.close()
            raise CallFailed("the Realtime API didn't confirm the session") from None
        if self._ended.is_set():
            await self.close()
            raise CallFailed(self.end_reason or "the session closed")

    # ---- the call ------------------------------------------------------------------
    async def run(self, *, listen: bool = True) -> str:
        """Talk until the far end ends the call. Cancelled on hang-up. Returns why it ended."""
        mic = self.mic = asyncio.create_task(self._pump_mic(), name="mic") if listen else None
        try:
            if mic:
                mic.add_done_callback(self._mic_done)
            if self.persona.greeting:
                await self._say(self.persona.greeting, purpose="greeting")
            else:  # a scene already in progress: the model opens, without waiting for the caller
                await self._respond("scene")
            if not listen:  # the operator reading the directory
                await asyncio.wait_for(self._greeting_done.wait(), 45)
                if self._ended.is_set():
                    return "disconnected"
                await asyncio.wait_for(self.audio.player.drained(), 30)
                if self.persona.aside:
                    await self._respond("aside", instructions=self.persona.aside)
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(self._aside_done.wait(), 20.0)
                    await asyncio.wait_for(self.audio.player.drained(), 30)
                return "done"
            deadline = time.monotonic() + self.cfg.call.max_minutes * 60
            while not self._ended.is_set():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._ended.wait(), 1.0)
                now = time.monotonic()
                if self.audio.player.busy:
                    self._activity = now
                if now - self._activity > self.cfg.call.idle_hangup_s:
                    self._end("idle")
                elif now > deadline:
                    self._end("time limit")
            return self.end_reason or "ended"
        finally:
            self.detach()
            if mic:
                mic.cancel()
                await asyncio.gather(mic, return_exceptions=True)

    def _mic_done(self, task):
        if not task.cancelled() and task.exception():
            self._end("audio failure")

    def detach(self):
        if self.hung_up:
            return
        self.hung_up = True
        if self.mic:
            self.mic.cancel()
            self.audio.stop_listening()
        for task in tuple(self._tasks):
            if task is not asyncio.current_task():
                task.cancel()

    async def finish(self, *, save: bool = True) -> None:
        """After hang-up (or the far end ending): maybe save a note, then close."""
        self.detach()
        try:
            if self.sent_audio:
                # Order a server acknowledgement after the last mic append. Without it we can't be sure every
                # transcript arrived, so no note or rumor; but the call still counts.
                try:
                    self._session_ready.clear()
                    await self._send({"type": "session.update", "session": {"type": "realtime"}})
                    await asyncio.wait_for(self._session_ready.wait(), 1.5)
                    await asyncio.sleep(0.35)
                except Exception:  # noqa: BLE001 - a timeout, or the socket is already closed
                    self.forget = True
                if self._ended.is_set() and self.end_reason not in ("idle", "time limit"):
                    self.forget = True
            if self.pending:
                try:
                    await asyncio.wait_for(self.settled.wait(), 1.5)
                except TimeoutError:
                    self.forget = True
            if self.pending or not self.cfg.openai.transcribe_model:
                self.forget = True
            if self.forget:
                self.transcript.clear()
            if save and self.persona.remember:
                recorded = self.memory.record_call(
                    generation=self.persona.generation, character_id=self.persona.memory_id
                )
                if (
                    recorded
                    and self.cfg.memory.save_summaries
                    and self.memory.mode == "summaries"
                    and self.user_spoke
                    and not self.forget
                    and self._ws is not None
                    and self._receiver
                    and not self._receiver.done()
                ):
                    summary, notes = parse_summary(await self._request_summary())
                    if (summary or notes) and not self.pending and not self.forget:
                        if self.cfg.memory.retention_days or (
                            self.persona.dial != 1 and not self.cfg.memory.share_name
                        ):
                            notes = []
                        self.memory.save_call_summary(
                            summary,
                            notes,
                            self.started,
                            generation=self.persona.generation,
                            character_id=self.persona.memory_id,
                        )
                        log.info("saved a note for %s", self.persona.memory_id)
        except Exception:  # noqa: BLE001 - suppress private error detail
            self.forget = True
            log.warning("note unavailable")
        finally:
            await self.close()

    async def close(self) -> None:
        async with self._closing:
            await self._close()

    async def _close(self):
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._ws.close(), 3)
        if self._receiver is not None:
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await asyncio.wait_for(self._receiver, 5)
        pending = list(self._tasks)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        self._ws = None

    # ---- sending -------------------------------------------------------------------
    async def _send(self, event: dict) -> None:
        async with self._send_lock:
            if self.hung_up and event["type"] == "input_audio_buffer.append":
                return
            await asyncio.wait_for(self._ws.send(json.dumps(event)), 5)

    async def _pump_mic(self) -> None:
        q = self.audio.listen()
        down = Downsampler(self.audio.factor)
        player, a = self.audio.player, self.cfg.audio
        while True:
            x = down(await asyncio.wait_for(q.get(), 6))
            self.sent_audio = True
            if a.half_duplex and player.recently_active(a.holdoff_s):
                x = np.zeros_like(x)  # keep the clock running; the API hears silence
            await self._send(
                {"type": "input_audio_buffer.append", "audio": base64.b64encode(float_to_pcm16(x)).decode("ascii")}
            )

    async def _change_volume(self, direction: int) -> None:
        """ "Volume up" / "volume down": step the handset, drop the reply to it, beep at the new level."""
        self._quiet_until = time.monotonic() + 3.0
        await self._cancel_response()
        self.audio.player.clear()
        self._up.reset()
        try:
            _, at_limit = await asyncio.to_thread(self.audio.volume.step, direction)
        except Exception as e:  # noqa: BLE001 - a mixer hiccup must never end the call
            log.warning("volume change failed (%s)", type(e).__name__)
            return
        self.audio.player.play(self.audio.tones.volume_beep(direction, at_limit), tag="tone")

    async def _say(self, text: str, *, purpose: str = "line") -> None:
        """Have the persona's voice speak ``text`` word for word."""
        await self._cancel_response()
        self.audio.player.clear()
        self._up.reset()
        self._response_idle.clear()
        await self._send(
            {
                "type": "response.create",
                "response": {
                    "instructions": f'Say exactly this, word for word, and nothing else: "{text}"',
                    "metadata": {"purpose": purpose},
                },
            }
        )

    async def _respond(self, purpose: str, *, instructions: str | None = None) -> None:
        """A model-led spoken response: the session's instructions, or ``instructions`` for this one only."""
        await self._cancel_response()
        self.audio.player.clear()
        self._up.reset()
        self._response_idle.clear()
        response: dict = {"metadata": {"purpose": purpose}}
        if instructions:
            response["instructions"] = instructions
        await self._send({"type": "response.create", "response": response})

    async def _continue_scene(self) -> None:
        """Nobody has spoken up: let the argument on the crossed line run on."""
        await asyncio.wait_for(self.audio.player.drained(), 30)
        await asyncio.sleep(0.4)
        if self.user_spoke or self.hung_up or self._ended.is_set() or not self._response_idle.is_set():
            return
        self._scene_turns += 1
        await self._respond("scene")

    def _note(self, speaker: str, words: str) -> None:
        """Keep the words of the call for the Chisme Engine (RAM only, never logged)."""
        words = (words or "").strip()[:MAX_TRANSCRIPT_CHARS]
        if not words or self.hung_up:
            return
        self.transcript.append((speaker, words))
        self._transcript_chars += len(words)
        while self._transcript_chars > MAX_TRANSCRIPT_CHARS and len(self.transcript) > 1:
            self._transcript_chars -= len(self.transcript.pop(0)[1])

    async def _cancel_response(self) -> None:
        if not self._response_idle.is_set():
            await self._send({"type": "response.cancel"})
            try:
                await asyncio.wait_for(self._response_idle.wait(), 2.0)
            except TimeoutError:
                self._response_idle.set()

    async def _finish_speaking(self) -> None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._response_idle.wait(), 15.0)
        await asyncio.wait_for(self.audio.player.drained(), 30)

    async def _request_summary(self) -> str:
        await self._cancel_response()
        self._summary = asyncio.get_running_loop().create_future()
        await self._send(
            {
                "type": "response.create",
                "response": {
                    "conversation": "none",  # read the call, but don't add the note to it
                    "output_modalities": ["text"],
                    "instructions": SUMMARY_PROMPT,
                    "metadata": {"purpose": "summary"},
                },
            }
        )
        try:
            return await asyncio.wait_for(self._summary, 30.0)
        except TimeoutError:
            log.warning("no call note from the Realtime API within 30 s")
            return ""

    # ---- receiving -----------------------------------------------------------------
    def _end(self, reason: str) -> None:
        if not self._ended.is_set():
            self.end_reason = reason
            self._ended.set()
            self._greeting_done.set()
            self._aside_done.set()
            self._response_idle.set()

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)

    def _task_done(self, task):
        self._tasks.discard(task)
        if not task.cancelled() and task.exception():
            self.forget = True
            self._end("disconnected")

    async def _receive(self) -> None:
        try:
            async for raw in self._ws:
                try:
                    self.handle(json.loads(raw))
                except Exception:  # noqa: BLE001 - suppress private error detail
                    self.forget = True
                    self._end("invalid event")
        except Exception as e:  # noqa: BLE001
            if not self.hung_up:
                log.warning("Realtime connection lost (%s)", type(e).__name__)
        finally:
            if self._summary is not None and not self._summary.done():
                self._summary.set_result("")
            self._response_idle.set()
            if not self.hung_up or self.pending:
                self.forget = True
            self._end(self.end_reason or "disconnected")
            self._session_ready.set()  # wake connect() if it is still waiting

    def handle(self, ev: dict) -> None:
        kind = ev.get("type", "")
        if kind == "session.updated":
            self._session_ready.set()
        elif kind == "response.created":
            ours = ((ev.get("response") or {}).get("metadata") or {}).get("purpose")
            # The API answers "volume up" on its own; the phone has already handled it with a beep.
            self._dropping_reply = ours is None and time.monotonic() < self._quiet_until
            if self._dropping_reply:
                self._spawn(self._send({"type": "response.cancel"}))
            self._response_idle.clear()
        elif kind in ("response.output_audio.delta", "response.audio.delta"):
            if not self.hung_up:
                self._activity = time.monotonic()
                if self.first:
                    self.first = False
                    metrics["first_packet_ms"] = round((self._activity - self.opened) * 1000)
                if self.turn_end:
                    metrics["response_ms"] = round((self._activity - self.turn_end) * 1000)
                    self.turn_end = None
                if self._dropping_reply:
                    return
                pcm = self._up(pcm16_to_float(base64.b64decode(ev["delta"])))
                try:
                    self.audio.player.play(pcm, tag=ev.get("item_id") or "reply")
                except BufferError:  # far more audio queued than anyone could be listening to: cut this reply short
                    self._dropping_reply = True
                    log.warning("playback backlog: cutting a reply short")
                    self._spawn(self._send({"type": "response.cancel"}))
        elif kind == "input_audio_buffer.speech_stopped":
            self.turn_end = time.monotonic()
        elif kind in ("input_audio_buffer.speech_started", "input_audio_buffer.committed"):
            if len(self.pending) >= 128:
                self.forget = True
                self._end("disconnected")
                return
            self.pending.add(ev.get("item_id"))
            self.settled.clear()
            self.user_spoke = True
            if self.hung_up and self._summary is not None:
                self.forget = True
            if not self.hung_up and kind.endswith("started"):
                self._activity = time.monotonic()
                self._barge_in()
        elif kind.startswith("conversation.item.input_audio_transcription.") and kind.endswith(("completed", "failed")):
            text = ev.get("transcript") or ""
            # A failed transcription might have hidden "forget this call", so it counts as one, and so does a
            # blank one that arrives after hang-up (words cut off by the hook). A blank one during the call is
            # just a cough or handset noise.
            blank_after_hang_up = not text.strip() and self.hung_up
            if kind.endswith("failed") or blank_after_hang_up or FORGET.search(text.replace("'", "").replace("’", "")):
                self.forget = True
            if ERASE_COMMAND.fullmatch(text):
                self.forget = True
            self.pending.discard(ev.get("item_id"))
            if not self.pending:
                self.settled.set()
            if self.cfg.callbacks.enabled:
                command = text.lower().strip(" .!?")
                if command == "call me back":
                    self.callback_requested = True
                elif command == "cancel my callback" and not self.hung_up:
                    self.callback_requested = False
                    self.cancel_callback()
            if not self.hung_up:
                self._note("Caller", text)
                self._spawn(self._heard(text))
        elif kind in ASSISTANT_TRANSCRIPT_EVENTS:
            self._note(" and ".join(self.persona.scene_pair) or self.persona.name, ev.get("transcript") or "")
        elif kind == "response.done":
            response = ev.get("response") or {}
            tokens = (response.get("usage") or {}).get("total_tokens")
            if isinstance(tokens, int):
                metrics["tokens"] += tokens
            purpose = (response.get("metadata") or {}).get("purpose")
            if purpose == "greeting":
                self._greeting_done.set()
            elif purpose == "scene":
                self._greeting_done.set()
                if (
                    self._scene_turns < self.persona.scene_turns
                    and not self.user_spoke
                    and not self.hung_up
                    and response.get("status") == "completed"
                ):
                    self._spawn(self._continue_scene())
            elif purpose == "aside":
                self._aside_done.set()
            elif purpose == "summary" and self._summary is not None and not self._summary.done():
                self._summary.set_result(response_text(response))
            if response.get("status") == "failed":
                details = response.get("status_details") or {}
                log.warning("a response failed (%s)", (details.get("error") or {}).get("code") or details.get("type")
                            or "unknown")
            self._response_idle.set()
        elif kind == "error":
            err = ev.get("error") or {}
            code = err.get("code")
            if code == "response_cancel_not_active":
                log.debug("nothing to cancel")
            else:
                log.warning("Realtime API error (%s)", code or err.get("type") or "unknown")  # no message text
                # Before the session is ready, or if the session itself is gone, the call can't go on. Anything
                # else (a rejected truncate, an overlapping response.create...) only spoils one request.
                if not self._session_ready.is_set() or code in FATAL_ERRORS:
                    self._end("API error")
                    self._session_ready.set()

    def _barge_in(self) -> None:
        """The caller started talking: stop the voice and tell the API how much was heard."""
        player = self.audio.player
        tag = player.current_tag
        if not player.busy or tag is None:
            return
        heard_ms = player.played_ms(tag)
        player.clear()
        self._up.reset()
        self._spawn(
            self._send(
                {"type": "conversation.item.truncate", "item_id": tag, "content_index": 0, "audio_end_ms": heard_ms}
            )
        )

    async def _heard(self, text: str) -> None:
        """Spoken commands, from the input transcription. The words themselves are not kept."""
        if not text.strip() or self.hung_up:
            return
        self.user_spoke = True
        if self._awaiting_code:
            self._awaiting_code = False
            if ERASE_CODE_WORD.fullmatch(text):
                self.forget = True
                self.detach()
                self.audio.player.clear()
                self.transcript.clear()
                self._end("erased")
                self.on_wipe()
                if self._ws:
                    await self._ws.close()
            else:
                await self._say("Memory erase canceled.")
            return
        direction = handset_volume.command(text)
        if direction and getattr(self.audio, "volume", None) is not None:
            await self._change_volume(direction)
            return
        if ERASE_COMMAND.fullmatch(text):
            self._awaiting_code = True
            await self._say("Say the code word to confirm erasing all memory.")
            return
        if FORGET.search(text.replace("'", "").replace("’", "")):
            self.forget = True
            await self._say("Of course. I won't keep a note of this call.")
