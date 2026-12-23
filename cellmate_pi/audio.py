"""Handset audio: one full-duplex stream at the handset's own rate (48 kHz on the POP Phone),
converted to and from the 24 kHz mono PCM16 the Realtime API uses.

The sound-card callback only copies samples. Resampling and network work happen
on the asyncio side.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import threading
import time

import numpy as np

log = logging.getLogger(__name__)

API_RATE = 24000


# ---- sample-rate conversion --------------------------------------------------
def lowpass_taps(rate: int, cutoff_hz: float = 10500.0, numtaps: int = 47) -> np.ndarray:
    """Windowed-sinc low-pass, unity gain at DC."""
    m = np.arange(numtaps) - (numtaps - 1) / 2
    fc = cutoff_hz / rate
    h = 2 * fc * np.sinc(2 * fc * m) * np.hamming(numtaps)
    return (h / h.sum()).astype(np.float32)


class Downsampler:
    """Handset rate -> 24 kHz by an integer factor. Keeps filter state between blocks."""

    def __init__(self, factor: int):
        self.factor = factor
        self.taps = lowpass_taps(API_RATE * factor) if factor > 1 else None
        self.reset()

    def reset(self) -> None:
        self.hist = np.zeros(len(self.taps) - 1, np.float32) if self.taps is not None else None
        self.phase = 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if self.factor == 1:
            return x
        buf = np.concatenate([self.hist, x])
        y = np.convolve(buf, self.taps, mode="valid")
        self.hist = buf[len(buf) - len(self.hist):]
        out = y[self.phase::self.factor]
        self.phase = (self.phase - len(y)) % self.factor
        return out


class Upsampler:
    """24 kHz -> handset rate by an integer factor. Keeps filter state between blocks."""

    def __init__(self, factor: int):
        self.factor = factor
        self.taps = lowpass_taps(API_RATE * factor) * factor if factor > 1 else None
        self.reset()

    def reset(self) -> None:
        self.hist = np.zeros(len(self.taps) - 1, np.float32) if self.taps is not None else None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if self.factor == 1:
            return x
        z = np.zeros(len(x) * self.factor, np.float32)
        z[::self.factor] = x
        buf = np.concatenate([self.hist, z])
        y = np.convolve(buf, self.taps, mode="valid").astype(np.float32)
        self.hist = buf[len(buf) - len(self.hist):]
        return y


def pcm16_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data, "<i2").astype(np.float32) / 32768.0


def float_to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767).astype("<i2").tobytes()


# ---- call-progress tones (North American) -------------------------------------
class Tones:
    def __init__(self, rate: int, level: float):
        self.rate, self.level = rate, level

    def _mix(self, freqs: tuple[float, ...], seconds: float, *, fade: bool = True) -> np.ndarray:
        t = np.arange(int(self.rate * seconds)) / self.rate
        y = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs) * self.level
        if fade:  # 5 ms ramps so tones start and stop without a click
            n = min(len(y) // 2, int(self.rate * 0.005))
            ramp = np.linspace(0.0, 1.0, n)
            y[:n] *= ramp
            y[len(y) - n:] *= ramp[::-1]
        return y.astype(np.float32)

    def _silence(self, seconds: float) -> np.ndarray:
        return np.zeros(int(self.rate * seconds), np.float32)

    def dial(self) -> np.ndarray:
        """350 + 440 Hz. One second holds whole cycles of both, so it loops seamlessly."""
        return self._mix((350, 440), 1.0, fade=False)

    def ringback(self) -> np.ndarray:
        return np.concatenate([self._mix((440, 480), 2.0), self._silence(4.0)])

    def ring(self) -> np.ndarray:
        """An incoming call, heard through the earpiece (there's no bell): a 20 Hz
        warbled 1000 + 1250 Hz trill, 2 s on and 4 s off, a little louder than dial tone."""
        trill = self._mix((1000, 1250), 2.0)
        t = np.arange(len(trill)) / self.rate
        warble = (0.5 + 0.5 * np.sin(2 * np.pi * 20 * t)).astype(np.float32)
        return np.concatenate([np.clip(trill * warble * 2.0, -1.0, 1.0), self._silence(4.0)])

    def volume_beep(self, direction: int, at_limit: bool = False) -> np.ndarray:
        """After "volume up/down": one short beep (higher for up), or two low blips at the limit."""
        if at_limit:
            return np.concatenate([self._mix((440,), 0.07), self._silence(0.06), self._mix((440,), 0.07)])
        return self._mix((880 if direction > 0 else 660,), 0.12)

    def reorder(self) -> np.ndarray:
        """Fast busy: the far end has gone and the handset is still up."""
        return np.concatenate([self._mix((480, 620), 0.25), self._silence(0.25)])

    def sit(self) -> np.ndarray:
        """The three rising tones before 'the number you have dialed is not in service'."""
        return np.concatenate([self._mix((913.8,), 0.274), self._mix((1370.6,), 0.274),
                               self._mix((1776.7,), 0.380), self._silence(0.5)])


# ---- output ---------------------------------------------------------------------
class Player:
    """What the earpiece plays. Written from asyncio, read by the sound-card callback.

    ``play`` queues audio tagged with the Realtime item it belongs to, so a barge-in
    can tell the API how much of that item was actually heard. ``loop`` repeats a
    tone until ``clear``.
    """

    def __init__(self, rate: int, gain: float = 1.0, clock=time.monotonic):
        self.rate, self.gain, self.clock = rate, gain, clock
        self._lock = threading.Lock()
        self._queue: collections.deque[tuple[np.ndarray, str]] = collections.deque()
        self._pos = 0
        self._loop: np.ndarray | None = None
        self._loop_pos = 0
        self._played: dict[str, int] = {}
        self.current_tag: str | None = None
        self.last_output_at = 0.0
        self.room = None

    def play(self, samples: np.ndarray, tag: str = "audio") -> None:
        if samples.size:
            with self._lock:
                # A bound on memory, well above any spoken reply: 2 minutes (about 23 MB at 48 kHz).
                if len(self._queue) >= 8192 or sum(len(x) for x, _ in self._queue) + len(samples) > self.rate * 120:
                    raise BufferError("playback backlog")
                self._queue.append((np.asarray(samples, np.float32), tag))

    def loop(self, samples: np.ndarray) -> None:
        with self._lock:
            self._queue.clear()
            self._pos = 0
            self._loop, self._loop_pos = np.asarray(samples, np.float32), 0

    def clear(self) -> None:
        with self._lock:
            self._queue.clear()
            self._pos = 0
            self._loop = None

    def reset(self) -> None:
        """New call: forget what was played for earlier items."""
        with self._lock:
            self._queue.clear()
            self._pos = 0
            self._loop = None
            self._played.clear()
            self.current_tag = None

    @property
    def busy(self) -> bool:
        with self._lock:
            return bool(self._queue) or self._loop is not None

    def recently_active(self, holdoff_s: float) -> bool:
        return self.busy or self.clock() - self.last_output_at < holdoff_s

    def played_ms(self, tag: str) -> int:
        with self._lock:
            return self._played.get(tag, 0) * 1000 // self.rate

    async def drained(self, poll_s: float = 0.02) -> None:
        while self.busy:
            await asyncio.sleep(poll_s)

    def read(self, frames: int) -> np.ndarray:
        out = np.zeros(frames, np.float32)
        n = 0
        with self._lock:
            while n < frames and self._queue:
                samples, tag = self._queue[0]
                take = min(frames - n, len(samples) - self._pos)
                out[n:n + take] = samples[self._pos:self._pos + take]
                self._played[tag] = self._played.get(tag, 0) + take
                self.current_tag = tag
                n += take
                self._pos += take
                if self._pos >= len(samples):
                    self._queue.popleft()
                    self._pos = 0
            loop = self._loop
            while n < frames and loop is not None and len(loop):
                take = min(frames - n, len(loop) - self._loop_pos)
                out[n:n + take] = loop[self._loop_pos:self._loop_pos + take]
                n += take
                self._loop_pos = (self._loop_pos + take) % len(loop)
        if n:
            self.last_output_at = self.clock()
        if self.gain != 1.0:
            np.clip(out * self.gain, -1.0, 1.0, out=out)
        room = self.room
        if room is not None:
            room.mix(out)
        return out


# ---- the sound card ---------------------------------------------------------------
def find_device(name: str) -> tuple[int | None, int | None]:
    """Input and output device indexes whose names contain ``name`` (case-insensitive)."""
    import sounddevice as sd

    if name.strip().lower() in ("", "default"):
        return None, None
    devices = sd.query_devices()
    matches = [i for i, d in enumerate(devices) if name.lower() in d["name"].lower()]
    inp = next((i for i in matches if devices[i]["max_input_channels"] > 0), None)
    out = next((i for i in matches if devices[i]["max_output_channels"] > 0), None)
    if inp is None or out is None:
        raise RuntimeError(f'No sound device matching "{name}" with both a mic and an earpiece.\n'
                           f"Devices found:\n{devices}")
    return inp, out


def _offer(q: asyncio.Queue, block: np.ndarray) -> None:
    if q.full():  # the network fell behind: drop the oldest block rather than lag forever
        q.get_nowait()
    q.put_nowait(block)


class AudioIO:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rate = cfg.sample_rate
        self.factor = self.rate // API_RATE
        self.block = self.rate // 50  # 20 ms
        self.player = Player(self.rate, cfg.output_gain)
        self.tones = Tones(self.rate, cfg.tone_level)
        self._mic: tuple[asyncio.AbstractEventLoop, asyncio.Queue] | None = None
        self._stream = None
        self.xruns = self.underflows = self.overflows = 0
        self.volume = None  # cellmate_pi.volume.Volume, set at start-up when the handset has a mixer
        self.last_callback = time.monotonic()

    def open(self) -> None:
        import sounddevice as sd

        inp, out = find_device(self.cfg.device)
        out_ch = 1
        try:
            sd.check_output_settings(device=out, channels=1, dtype="float32", samplerate=self.rate)
        except Exception:  # noqa: BLE001 — the POP Phone's earpiece only takes stereo
            out_ch = 2
        self._stream = sd.Stream(device=(inp, out), samplerate=self.rate, blocksize=self.block,
                                 channels=(1, out_ch), dtype="float32", latency="low", callback=self._callback)
        self._stream.start()
        names = sd.query_devices()
        log.info("audio: %s in, %s out (%d ch) at %d Hz", names[inp]["name"] if inp is not None else "default",
                 names[out]["name"] if out is not None else "default", out_ch, self.rate)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def listen(self) -> asyncio.Queue:
        """Start delivering 20 ms mic blocks (float32, handset rate) to a new queue."""
        q: asyncio.Queue = asyncio.Queue(maxsize=50)
        self._mic = (asyncio.get_running_loop(), q)
        return q

    def stop_listening(self) -> None:
        self._mic = None

    def _callback(self, indata, outdata, frames, time_info, status) -> None:
        self.last_callback = time.monotonic()
        if status:
            self.xruns += 1
            self.underflows += int(status.output_underflow)
            self.overflows += int(status.input_overflow)
        outdata[:] = self.player.read(frames)[:, None]
        mic = self._mic
        if mic is not None:
            loop, q = mic
            try:
                loop.call_soon_threadsafe(_offer, q, indata[:, 0].copy())
            except RuntimeError:  # the event loop has closed
                self._mic = None
