"""Rotary outside line. Call control and audio stay outside the AI conversation."""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import re
import shutil
import subprocess
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from .audio import dial_tone

log = logging.getLogger(__name__)

UNAVAILABLE = "I'm sorry, there's no outside line available right now."
MANAGER = "org.ofono.VoiceCallManager"
VOICE_CALL = "org.ofono.VoiceCall"
DIGIT_TIMEOUT = 4.0
POLL = 0.25


class Unavailable(Exception):
    pass


@dataclass(frozen=True)
class Incoming:
    modem: str
    path: str


@dataclass(frozen=True)
class RingChanged:
    incoming: Incoming | None


@dataclass(frozen=True)
class Finished:
    session: Session


def start_ring() -> None:
    log.info("Outside line ringing")


def stop_ring() -> None:
    log.info("Outside line stopped ringing")


def bluetooth_blocked() -> bool:
    radios = [radio for radio in Path("/sys/class/rfkill").glob("rfkill*")
              if (radio / "type").read_text().strip() == "bluetooth"]
    return bool(radios) and all(
        any((radio / flag).read_text().strip() == "1" for flag in ("soft", "hard"))
        for radio in radios
    )


class Ofono:
    """A bounded system bus client. Only call paths and state leave this class."""

    async def __aenter__(self):
        from dbus_next import BusType, Message, MessageType
        from dbus_next.aio import MessageBus

        self.message = Message
        self.reply_type = MessageType.METHOD_RETURN
        self.bus = MessageBus(bus_type=BusType.SYSTEM)
        try:
            await asyncio.wait_for(self.bus.connect(), 3)
        except BaseException:
            self.bus.disconnect()
            raise
        return self

    async def __aexit__(self, *_):
        self.bus.disconnect()
        await self.bus.wait_for_disconnect()

    async def call(self, path, interface, member, signature="", body=None):
        reply = await asyncio.wait_for(self.bus.call(self.message(
            destination="org.ofono", path=path, interface=interface, member=member,
            signature=signature, body=body or [],
        )), 5)
        if reply.message_type != self.reply_type:
            raise Unavailable()
        return reply.body

    async def modem(self):
        if bluetooth_blocked():
            raise Unavailable()
        rows, = await self.call("/", "org.ofono.Manager", "GetModems")
        paths = [
            path for path, props in rows
            if getattr(props.get("Type"), "value", None) == "hfp" and props["Powered"].value
            and MANAGER in props["Interfaces"].value
        ]
        if len(paths) != 1:
            raise Unavailable()
        return paths[0]

    async def calls(self, modem):
        rows, = await self.call(modem, MANAGER, "GetCalls")
        return {path: props["State"].value for path, props in rows}


class RingMonitor:
    def __init__(self, emit):
        self.emit = emit
        self.stop = threading.Event()
        self._thread = threading.Thread(target=lambda: asyncio.run(self._watch()), name="outside-ring", daemon=True)

    def start(self):
        self._thread.start()

    def close(self):
        self.stop.set()
        if self._thread.ident is not None:
            self._thread.join()

    async def _watch(self):
        previous = None
        while not self.stop.is_set():
            try:
                async with Ofono() as bus:
                    while not self.stop.is_set():
                        modem = await bus.modem()
                        calls = await bus.calls(modem)
                        incoming = next((Incoming(modem, path) for path, state in calls.items()
                                         if state == "incoming"), None)
                        if incoming != previous:
                            self.emit(RingChanged(incoming))
                            previous = incoming
                        await asyncio.sleep(POLL)
            except ImportError:
                log.warning("Outside line needs the optional D-Bus dependency")
                return
            except (Unavailable, OSError, TimeoutError, EOFError):
                if previous is not None:
                    self.emit(RingChanged(None))
                    previous = None
                await asyncio.sleep(1)


def _graph():
    result = subprocess.run(["pw-dump"], capture_output=True, check=True, timeout=2)
    return json.loads(result.stdout)


def _nodes(graph):
    return {
        info["props"]["node.name"]: (node["id"], info["props"])
        for node in graph
        if node["type"] == "PipeWire:Interface:Node"
        and (info := node.get("info", {})).get("props", {}).get("node.name")
    }


class AudioRoute:
    def __init__(self, cfg):
        self.usb_source = cfg.handset_source
        self.usb_sink = cfg.handset_sink
        self.processes = []

    def ready(self):
        if not self.usb_source or not self.usb_sink or not shutil.which("pw-loopback"):
            raise Unavailable()
        result = subprocess.run(["wireplumber", "--version"], capture_output=True, check=True, timeout=2)
        version = re.search(rb"Linked with libwireplumber (\d+)\.(\d+)", result.stdout)
        if not version or tuple(map(int, version.groups())) < (0, 5):
            # Earlier WirePlumber policy can fall back to a different mic or speaker.
            raise Unavailable()
        self.usb_nodes(_nodes(_graph()))

    def usb_nodes(self, nodes):
        result = []
        for name, media_class in ((self.usb_source, "Audio/Source"), (self.usb_sink, "Audio/Sink")):
            node_id, props = nodes.get(name, (None, {}))
            if not name.startswith("alsa_") or props.get("media.class") != media_class:
                raise Unavailable()
            result.append((node_id, props))
        return result

    def connect(self, modem, cleanup):
        address = modem.rsplit("/dev_", 1)[-1].replace("_", ":").upper()
        nodes = _nodes(_graph())
        usb_source, usb_sink = self.usb_nodes(nodes)

        def sco_node(kind):
            matches = [
                node for node in nodes.values()
                if node[1].get("api.bluez5.address", "").upper() == address
                and node[1].get("factory.name") == f"api.bluez5.sco.{kind}"
            ]
            return matches[0] if len(matches) == 1 else None

        source, sink = sco_node("source"), sco_node("sink")
        if not source or not sink:
            return False

        def props(name, target):
            serial = int(target[1]["object.serial"])
            return (f"{{ node.name = {name} target.object = {serial} "
                    "node.dont-reconnect = true node.dont-fallback = true node.dont-move = true }")

        self.links = []
        for direction, (capture, playback) in enumerate(((source, usb_sink), (usb_source, sink))):
            name = f"cellmate-outside-{direction}-{time.monotonic_ns()}"
            capture_name, playback_name = name + "-capture", name + "-playback"

            process = subprocess.Popen(
                ["pw-loopback", "-c", "1", "-m", "[ MONO ]",
                 "--capture-props", props(capture_name, capture), "--playback-props", props(playback_name, playback)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            cleanup.callback(self.stop, process)
            self.processes.append(process)
            self.links.append((capture[0], capture_name, playback_name, playback[0]))
        return True

    def linked(self):
        graph = _graph()
        nodes = _nodes(graph)
        links = {(item["info"]["output-node-id"], item["info"]["input-node-id"])
                 for item in graph if item["type"] == "PipeWire:Interface:Link"
                 and item.get("info", {}).get("state") == "active"}
        return all(capture in nodes and playback in nodes
                   and (source, nodes[capture][0]) in links and (nodes[playback][0], sink) in links
                   for source, capture, playback, sink in self.links)

    @staticmethod
    def stop(process):
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


class Session:
    def __init__(self, cfg, audio, dorothy, incoming=None):
        self.cfg, self.audio, self.dorothy = cfg, audio, dorothy
        self.incoming = incoming
        self.cancelled = threading.Event()
        self.digits = queue.SimpleQueue()
        self.collecting = incoming is None
        self._digits_lock = threading.Lock()

    def digit(self, digit):
        with self._digits_lock:
            if self.collecting:
                self.digits.put((str(digit), time.monotonic()))

    def stop_collecting(self):
        with self._digits_lock:
            self.collecting = False
            while not self.digits.empty():
                self.digits.get_nowait()

    def prompt(self, text):
        if not self.cancelled.is_set():
            self.audio.clear_abort()
            self.dorothy.say([text], cancelled=self.cancelled.is_set)

    async def number(self):
        self.prompt("Outside line.")
        sr = 16000
        tone = dial_tone(0.1, sr)
        digits = []
        deadline = None
        try:
            while not self.cancelled.is_set():
                if bluetooth_blocked():
                    raise Unavailable()
                try:
                    digit, at = self.digits.get_nowait()
                except queue.Empty:
                    if deadline is None:
                        self.audio.play(tone, sr)
                        await asyncio.sleep(0)
                    elif time.monotonic() >= deadline:
                        return "".join(digits)
                    else:
                        await asyncio.sleep(0.025)
                else:
                    if deadline is not None and at >= deadline:
                        return "".join(digits)
                    if len(digits) < 15:
                        digits.append(digit)
                    deadline = at + DIGIT_TIMEOUT
        finally:
            self.stop_collecting()
        return None

    def run(self):
        try:
            asyncio.run(self._run())
        except Exception:  # noqa: BLE001 - report failure by voice without retaining call data
            self.prompt(UNAVAILABLE)
        finally:
            self.stop_collecting()

    async def _run(self):
        if self.cancelled.is_set():
            return
        route = AudioRoute(self.cfg)
        route.ready()
        async with Ofono() as bus:
            modem = await bus.modem()
            path = None
            try:
                if self.incoming:
                    calls = await bus.calls(modem)
                    if modem != self.incoming.modem or calls.get(self.incoming.path) != "incoming":
                        return
                    if self.cancelled.is_set():
                        return
                    await bus.call(self.incoming.path, VOICE_CALL, "Answer")
                    path = self.incoming.path
                else:
                    number = await self.number()
                    if self.cancelled.is_set() or not number:
                        return
                    if bluetooth_blocked() or await bus.calls(modem):
                        raise Unavailable()
                    if self.cancelled.is_set():
                        return
                    try:
                        path, = await bus.call(modem, MANAGER, "Dial", "ss", [number, "default"])
                    finally:
                        del number
                self.audio.close_output()
                with ExitStack() as cleanup:
                    await self._bridge(bus, modem, path, route, cleanup)
                if not self.cancelled.is_set():
                    path = None
            finally:
                if path:
                    try:
                        await bus.call(path, VOICE_CALL, "Hangup")
                    except (Unavailable, OSError, TimeoutError, EOFError):
                        # The cellular gateway may already have removed the call.
                        pass

    async def _bridge(self, bus, modem, path, route, cleanup):
        routed = False
        answered = False
        linked = False
        audio_deadline = None
        while not self.cancelled.is_set():
            if bluetooth_blocked():
                raise Unavailable()
            state = (await bus.calls(modem)).get(path)
            if self.cancelled.is_set():
                return
            if state in (None, "disconnected"):
                if not answered or not linked:
                    raise Unavailable()
                return
            answered |= state == "active"
            if answered and audio_deadline is None:
                audio_deadline = time.monotonic() + 5
            if not routed:
                routed = route.connect(modem, cleanup)
            if routed:
                linked_now = route.linked()
                if linked and not linked_now:
                    raise Unavailable()
                linked = linked_now
            if not linked and audio_deadline is not None and time.monotonic() >= audio_deadline:
                raise Unavailable()
            if any(process.poll() is not None for process in route.processes):
                raise Unavailable()
            await asyncio.sleep(POLL)
