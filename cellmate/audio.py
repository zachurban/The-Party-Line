"""Microphone capture with voice-activity endpointing, playback, and tones.

The handset is half-duplex by design: while Cellmate is speaking, the mic is
not being listened to. That avoids the earpiece feeding back into the mic and
matches how people already use a phone with a slow talker on the other end.

``sounddevice`` (PortAudio) is imported lazily so the rest of the package —
and the test suite — works on machines with no audio stack.
"""

from __future__ import annotations

import functools
import logging
import math
import os
import queue
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

FRAME_MS = 30


def _sd():
    import sounddevice as sd  # noqa: PLC0415

    return sd


def rms_db(frame: np.ndarray) -> float:
    """Loudness of an int16 or float frame in dBFS."""
    x = frame.astype(np.float32)
    if frame.dtype == np.int16:
        x /= 32768.0
    rms = float(np.sqrt(np.mean(x * x)) + 1e-10)
    return 20.0 * np.log10(rms)


class HighPass:
    """First-order high-pass filter that keeps its state between frames.

    Handset mics pick up handling rumble and DC drift well below the voice
    band; on the test handset ~3/4 of the idle-line energy was under 40 Hz,
    which kept the loudness hovering at the speech threshold so a turn never
    ended. Endpointing looks at the filtered level; the audio sent to STT is
    left untouched.
    """

    def __init__(self, cutoff_hz: float = 100.0, sample_rate: int = 16000):
        self.a = 1.0 / (1.0 + 2.0 * np.pi * cutoff_hz / sample_rate)
        self.px = 0.0
        self.py = 0.0

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        x = frame.astype(np.float32)
        if frame.dtype == np.int16:
            x /= 32768.0
        y = np.empty_like(x)
        a, px, py = self.a, self.px, self.py
        for i, v in enumerate(x.tolist()):
            py = a * (py + v - px)
            px = v
            y[i] = py
        self.px, self.py = px, py
        return y


@dataclass
class Endpointer:
    """Decides, frame by frame, when an utterance starts and ends.

    Pure logic (no audio I/O) so it can be unit-tested with synthetic frames.
    The threshold adapts upward to the room's noise floor.
    """

    threshold_db: float = -42.0
    silence_to_end_s: float = 1.1
    min_speech_s: float = 0.25
    preroll_s: float = 1.0  # audio kept from before speech was confirmed; soft first words come late
    frame_s: float = FRAME_MS / 1000
    highpass_hz: float = 100.0  # 0 disables; only affects the speech/silence decision
    sample_rate: int = 16000
    holdoff_s: float = 0.0  # ignore the mic this long at the start (earpiece tail after playback)

    def __post_init__(self):
        self.reset()

    def reset(self):
        self.noise_floor = -70.0
        self.started = False
        self.loud = False
        self._skip = round(self.holdoff_s / self.frame_s)
        self._hp = HighPass(self.highpass_hz, self.sample_rate) if self.highpass_hz > 0 else None
        self.speech_frames = 0
        self.silent_frames = 0
        self.frames: list[np.ndarray] = []
        self.preroll: deque[np.ndarray] = deque(maxlen=max(1, int(self.preroll_s / self.frame_s)))

    @property
    def effective_threshold(self) -> float:
        return max(self.threshold_db, self.noise_floor + 12.0)

    def push(self, frame: np.ndarray) -> bool:
        """Feed one frame. Returns True when the utterance is complete."""
        if self._skip > 0:
            self._skip -= 1
            self.loud = False
            return False
        level = rms_db(self._hp(frame) if self._hp else frame)
        loud = self.loud = bool(level > self.effective_threshold)
        if not self.started:
            # Track the noise floor only while nobody is talking.
            if not loud:
                self.noise_floor = 0.95 * self.noise_floor + 0.05 * level
            self.preroll.append(frame)
            if loud:
                self.speech_frames += 1
                if self.speech_frames * self.frame_s >= self.min_speech_s:
                    self.started = True
                    self.frames.extend(self.preroll)
                    self.preroll.clear()
            else:
                self.speech_frames = 0
            return False
        self.frames.append(frame)
        self.silent_frames = 0 if loud else self.silent_frames + 1
        return self.silent_frames * self.frame_s >= self.silence_to_end_s

    def audio(self) -> np.ndarray:
        return np.concatenate(self.frames) if self.frames else np.zeros(0, dtype=np.int16)


class AudioDeviceError(RuntimeError):
    """A configured audio device can't be found or can't do what Cellmate needs."""


# ---- devices -----------------------------------------------------------------


@dataclass(frozen=True)
class DeviceInfo:
    index: int
    name: str
    hostapi: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float

    def channels(self, kind: str) -> int:
        return self.max_input_channels if kind == "input" else self.max_output_channels

    def describe(self, kind: str) -> str:
        return (f"[{self.index}] {self.name}  ({self.hostapi}, {self.channels(kind)} ch, "
                f"{self.default_samplerate:g} Hz)")


def query_devices() -> list[DeviceInfo]:
    """Every PortAudio device, with its host API's name."""
    sd = _sd()
    apis = sd.query_hostapis()
    out = []
    for i, d in enumerate(sd.query_devices()):
        api = d.get("hostapi", 0)
        out.append(DeviceInfo(int(d.get("index", i)), str(d["name"]),
                              str(apis[api]["name"]) if 0 <= api < len(apis) else "?",
                              int(d.get("max_input_channels", 0)), int(d.get("max_output_channels", 0)),
                              float(d.get("default_samplerate", 0.0))))
    return out


def format_devices(devices: list[DeviceInfo], kind: str) -> str:
    usable = [d for d in devices if d.channels(kind) > 0]
    if not usable:
        return f"  (no {kind} devices)"
    return "\n".join("  " + d.describe(kind) for d in usable)


def _default_index(kind: str) -> int | None:
    try:
        pair = _sd().default.device
        idx = pair[0 if kind == "input" else 1]
    except Exception:  # noqa: BLE001
        return None
    return None if idx is None or int(idx) < 0 else int(idx)


def _alsa_card_number(card_id: str, proc_asound: str | Path) -> int | None:
    """ALSA card id (e.g. "PCH", "Phone") -> card number, via /proc/asound/<id> -> cardN."""
    link = Path(proc_asound) / card_id
    try:
        target = os.readlink(link)
    except OSError:
        return None
    m = re.fullmatch(r"card(\d+)", Path(target).name)
    return int(m[1]) if m else None


_CARD_RE = re.compile(r"(?:(?:plug)?hw:)?CARD=([^,\s]+)(?:,\s*DEV=(\d+))?", re.IGNORECASE)


def resolve_device(spec, kind: str, devices: list[DeviceInfo] | None = None,
                   default_index: int | None = None, proc_asound: str | Path = "/proc/asound") -> DeviceInfo:
    """Turn ``audio.<kind>_device`` into one specific PortAudio device, or raise AudioDeviceError.

    In order of preference: an exact device name; an ALSA card id written as
    ``hw:CARD=<id>[,DEV=<n>]`` (stable across reboots and USB re-plugging, unlike
    card numbers); a substring matching exactly one device. A numeric index is
    accepted but warned about (it changes when devices come and go). ``"default"``
    is ALSA's/PortAudio's default device and is used only when written explicitly.
    Nothing ever falls back to another device: no match, or an ambiguous one, is an error.
    """
    setting = f"audio.{kind}_device"
    if devices is None:
        devices = query_devices()
    usable = [d for d in devices if d.channels(kind) > 0]

    def fail(why: str):
        raise AudioDeviceError(f"{setting} = {spec!r}: {why}.\nAvailable {kind} devices:\n"
                               f"{format_devices(devices, kind)}")

    if spec is None or isinstance(spec, bool) or (isinstance(spec, str) and not spec.strip()):
        fail('not set. Set it to part of a device name from the list below, or to "default" '
             "to use the system's default device")
    if isinstance(spec, int) or (isinstance(spec, str) and spec.strip().isdigit()):
        hit = [d for d in usable if d.index == int(spec)]
        if not hit:
            fail(f"no {kind} device has index {int(spec)}")
        log.warning("%s is a numeric index (%s); indexes change when devices are plugged in, "
                    "prefer part of the name", setting, spec)
        return hit[0]
    s = str(spec).strip()
    low = s.lower()
    if low == "default":
        named = [d for d in usable if d.name.lower() == "default"]
        if named:
            return named[0]
        idx = default_index if default_index is not None else _default_index(kind)
        hit = [d for d in usable if d.index == idx]
        if not hit:
            fail(f"there is no default {kind} device")
        return hit[0]
    exact = [d for d in usable if d.name.lower() == low]
    if len(exact) == 1:
        return exact[0]
    m = _CARD_RE.fullmatch(s)
    if m:
        card = _alsa_card_number(m[1], proc_asound)
        if card is None:
            fail(f"there is no ALSA card with id '{m[1]}' (see /proc/asound/cards)")
        tag = f"(hw:{card},{int(m[2] or 0)})"
        hit = [d for d in usable if tag in d.name]
        if len(hit) == 1:
            return hit[0]
        fail(f"ALSA card '{m[1]}' is card {card}, but no single {kind} device is named with {tag}")
    hit = [d for d in usable if low in d.name.lower()]
    if len(hit) == 1:
        return hit[0]
    if not hit:
        fail(f"no {kind} device name contains '{s}' (is it plugged in?)")
    fail(f"'{s}' matches {len(hit)} {kind} devices ({', '.join(d.name for d in hit)}); "
         "use more of the name, or hw:CARD=<id>")
    raise AssertionError  # unreachable


# ---- resampling ----------------------------------------------------------------

_RS_ZERO_CROSSINGS = 32  # filter half-length, in zero crossings of the narrower band's sinc
_RS_BETA = 8.6  # Kaiser window: ~86 dB stop-band attenuation
_RS_ROLLOFF = 0.95  # cutoff as a fraction of the lower Nyquist frequency


@functools.lru_cache(maxsize=16)
def _polyphase_bank(up: int, down: int) -> tuple[np.ndarray, int]:
    """Kaiser-windowed sinc low-pass at the up-sampled rate, split into ``up`` phases.

    Row ``p`` holds the taps for output samples whose position falls at phase
    ``p`` between two input samples, reversed so each output is one dot product
    with a contiguous window of the input.
    """
    cutoff = _RS_ROLLOFF * 0.5 / max(up, down)  # cycles per up-sampled sample
    half = _RS_ZERO_CROSSINGS * max(up, down)
    n = np.arange(-half, half + 1)
    h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.kaiser(2 * half + 1, _RS_BETA)
    h *= up / h.sum()  # unity gain once zero-stuffing has spread the input over `up` slots
    taps = -(-len(h) // up)
    h = np.concatenate([h, np.zeros(taps * up - len(h))])
    bank = h.reshape(taps, up).T[:, ::-1]
    return np.ascontiguousarray(bank, dtype=np.float32), half


def resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Band-limited sample-rate conversion (polyphase windowed sinc), float32 mono.

    Same pitch and level, no images: equivalent to zero-stuffing by
    ``up``, low-passing below the lower of the two Nyquist frequencies, and
    keeping every ``down``-th sample, but computing only the kept samples.
    The filter's delay is compensated, so output sample ``n`` lines up with
    input time ``n / sr_to``.
    """
    if sr_from == sr_to or x.size == 0:
        return x
    g = math.gcd(int(sr_from), int(sr_to))
    up, down = int(sr_to) // g, int(sr_from) // g
    bank, half = _polyphase_bank(up, down)
    taps = bank.shape[1]
    x = np.asarray(x, dtype=np.float32)
    n_out = (len(x) * up + down // 2) // down
    xp = np.concatenate([np.zeros(taps - 1, np.float32), x, np.zeros(half // up + taps + 1, np.float32)])
    windows = np.lib.stride_tricks.sliding_window_view(xp, taps)
    out = np.empty(n_out, np.float32)
    # Outputs n0, n0+up, n0+2*up, ... share one phase and step through the input `down` samples at
    # a time, so each phase is one matrix-vector product over a strided view of the input windows.
    for n0 in range(min(up, n_out)):
        pos = n0 * down + half
        j0, cnt = pos // up, -(-(n_out - n0) // up)
        out[n0::up] = windows[j0:j0 + (cnt - 1) * down + 1:down] @ bank[pos % up]
    return out


_resample = resample  # old name


# ---- shaping synthesized speech -----------------------------------------------


def trim_silence(x: np.ndarray, sr: int, threshold_db: float = -50.0, keep_s: float = 0.06,
                 frame_s: float = 0.005) -> np.ndarray:
    """Cut leading/trailing near-silence down to at most ``keep_s``.

    TTS voices pad each sentence with their own silence; trimming it first
    means the configured sentence gap is the only pause we add. Loudness is
    judged on short frames so one stray sample doesn't count as speech. A
    chunk with nothing above the threshold is returned unchanged.
    """
    if x.size == 0:
        return x
    f = max(1, int(sr * frame_s))
    nf = -(-len(x) // f)
    padded = np.zeros(nf * f, np.float32)
    padded[:len(x)] = x
    rms = np.sqrt(np.mean(padded.reshape(nf, f) ** 2, axis=1))
    loud = np.flatnonzero(rms > 10 ** (threshold_db / 20))
    if loud.size == 0:
        return x
    keep = int(keep_s * sr)
    return x[max(0, loud[0] * f - keep):min(len(x), (loud[-1] + 1) * f + keep)]


def edge_fade(x: np.ndarray, sr: int, ms: float = 3.0) -> np.ndarray:
    """Raised-cosine ramp over the first and last ``ms`` milliseconds (returns a copy).

    After trimming, a chunk's edges are normally its own near-silent margin and
    this changes nothing audible. It matters when a voice ends a sentence
    abruptly (no tail to trim): the jump from the last sample to the silent gap
    would otherwise be a click. 3 ms is far shorter than any speech sound.
    """
    y = np.array(x, dtype=np.float32, copy=True)
    n = min(len(y) // 2, int(sr * ms / 1000))
    if n:
        ramp = (np.sin(0.5 * np.pi * (np.arange(n) + 0.5) / n) ** 2).astype(np.float32)
        y[:n] *= ramp
        y[-n:] *= ramp[::-1]
    return y


def shape_chunk(x: np.ndarray, sr: int) -> np.ndarray:
    """A synthesized sentence, ready to queue: float32, silence trimmed, edges faded."""
    x = np.asarray(x)
    if x.dtype != np.float32:
        x = x.astype(np.float32) / (32768.0 if np.issubdtype(x.dtype, np.integer) else 1.0)
    return edge_fade(trim_silence(x, sr), sr)


# ---- playback ------------------------------------------------------------------


class Chunk:
    """Handle for one queued piece of audio; ``started_at`` is set when the card first takes it."""

    __slots__ = ("started_at", "dac_at")

    def __init__(self) -> None:
        self.started_at: float | None = None
        self.dac_at: float | None = None


class Player:
    """One output stream, opened once and kept running; plays silence when idle.

    Opening a PortAudio stream per sentence costs tens to hundreds of
    milliseconds and can click. Here the sound card pulls samples from a
    buffer in its callback; ``enqueue`` appends to the buffer, ``clear``
    empties it at once (hang-up). ``stream_factory(callback)`` must return a
    started or startable stream; it is injectable for tests.

    ``drained_at`` is the monotonic time at which the last queued sample was
    taken by the card (or the buffer was cleared). The earpiece goes quiet
    one output latency (``latency``) after that.
    """

    def __init__(self, stream_factory, sample_rate: int, channels: int = 1, clock=time.monotonic):
        self.sample_rate = sample_rate
        self.channels = channels
        self._clock = clock
        self._lock = threading.Lock()
        self._chunks: deque[tuple[np.ndarray, Chunk]] = deque()
        self._pos = 0  # read offset into _chunks[0]
        self._pending = 0  # samples not yet handed to the card
        self._started = threading.Event()  # set when the card first takes queued samples
        self.drained_at: float | None = None
        self.stream = stream_factory(self._callback)
        self.stream.start()

    @property
    def latency(self) -> float:
        lat = getattr(self.stream, "latency", 0.0)
        return float(lat or 0.0) if not isinstance(lat, (tuple, list)) else float(lat[-1] or 0.0)

    def _callback(self, outdata, frames, time_info, status):
        out = outdata[:, 0]
        current = getattr(time_info, "currentTime", None)
        dac = getattr(time_info, "outputBufferDacTime", None)
        dac_delay = dac - current if current and dac and dac >= current else None
        n = 0
        with self._lock:
            while n < frames and self._chunks:
                head, tok = self._chunks[0]
                if self._pos == 0 and tok.started_at is None:
                    tok.started_at = self._clock() + n / self.sample_rate
                    if dac_delay is not None:
                        tok.dac_at = tok.started_at + dac_delay
                take = min(frames - n, len(head) - self._pos)
                out[n:n + take] = head[self._pos:self._pos + take]
                n += take
                self._pos += take
                self._pending -= take
                if self._pos >= len(head):
                    self._chunks.popleft()
                    self._pos = 0
            if n and self._pending == 0:
                # The last queued sample sits n/sr into this buffer; the rest of the buffer is silence.
                self.drained_at = self._clock() + n / self.sample_rate
        if n:
            self._started.set()
        out[n:] = 0.0
        if outdata.shape[1] > 1:
            outdata[:, 1:] = outdata[:, :1]

    def enqueue(self, audio: np.ndarray) -> Chunk | None:
        if audio.size == 0:
            return None
        tok = Chunk()
        with self._lock:
            self._started.clear()
            self._chunks.append((np.ascontiguousarray(audio, dtype=np.float32), tok))
            self._pending += len(audio)
        return tok

    def pending(self) -> int:
        with self._lock:
            return self._pending

    def queued(self) -> int:
        """Chunks in the buffer, including the one the card is part-way through."""
        with self._lock:
            return len(self._chunks)

    def clear(self) -> None:
        with self._lock:
            if self._pending:
                self.drained_at = self._clock()
            self._chunks.clear()
            self._pos = 0
            self._pending = 0

    def wait_started(self, timeout: float) -> bool:
        return self._started.wait(timeout)

    def close(self) -> None:
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:  # noqa: BLE001
            log.debug("closing output stream failed", exc_info=True)


class AudioIO:
    # Chunks allowed in the output buffer at once: the one playing and the next. Enough that the
    # card never waits between sentences, little enough that a hang-up has little to throw away.
    MAX_QUEUED = 2

    def __init__(self, cfg, clock=time.monotonic):
        self.cfg = cfg.audio
        self._clock = clock
        self._abort = threading.Event()
        # monotonic times for the last utterance: last loud frame, and when listen() decided it was over
        self.speech_end: float | None = None
        self.endpoint: float | None = None
        self.endpoint_decided: float | None = None
        self._player: Player | None = None
        self._opened_for: int | None = None
        self.input_device: DeviceInfo | None = None
        self.output_device: DeviceInfo | None = None

    # ---- devices -------------------------------------------------------
    def resolve_devices(self) -> None:
        """Pin the configured input and output to specific devices; raise AudioDeviceError if not possible."""
        devices = query_devices()
        self.output_device = resolve_device(self.cfg.output_device, "output", devices)
        self._resolve_input(devices)

    def _resolve_input(self, devices=None) -> DeviceInfo:
        dev = resolve_device(self.cfg.input_device, "input", devices)
        try:
            _sd().check_input_settings(device=dev.index, channels=1, dtype="int16", samplerate=self.cfg.sample_rate)
        except Exception as e:  # PortAudioError or ValueError
            raise AudioDeviceError(
                f"audio.input_device = {self.cfg.input_device!r} -> {dev.describe('input')} can't record "
                f"{self.cfg.sample_rate} Hz mono ({e}). Use a device with rate conversion, such as ALSA's "
                '"default" set up by scripts/use_hw_audio.sh.') from e
        log.info("input: %s", dev.describe("input"))
        self.input_device = dev
        return dev

    def _output_format(self, dev: DeviceInfo, want: int, source_rate: int) -> tuple[int, int]:
        sd = _sd()
        rates = list(dict.fromkeys(r for r in (want, int(dev.default_samplerate), int(source_rate)) if r > 0))
        err = None
        for rate in rates:
            for ch in (1, 2):
                if ch > max(1, dev.max_output_channels):
                    continue
                try:
                    sd.check_output_settings(device=dev.index, channels=ch, dtype="float32", samplerate=rate)
                except Exception as e:  # noqa: BLE001
                    err = e
                    continue
                if rate != want:
                    log.warning("output device does not take %d Hz; using %d Hz", want, rate)
                return rate, ch
        raise AudioDeviceError(f"audio.output_device = {self.cfg.output_device!r} -> {dev.describe('output')} "
                               f"accepts none of {rates} Hz at 1-2 channels ({err})")

    def open_output(self, source_rate: int) -> None:
        """Open the persistent output stream (once; the voice and tones are resampled to its rate).

        It runs at ``audio.output_sample_rate`` (0 = the voice's own rate). The
        handset's codec only runs at 44.1/48 kHz, so converting once here, with
        a band-limited resampler, replaces whatever converter ALSA's plug
        would otherwise use.
        """
        want = int(self.cfg.output_sample_rate or source_rate)
        if self._player and self._opened_for == want:
            return
        if self.output_device is None or self.input_device is None:
            self.resolve_devices()
        dev = self.output_device
        rate, ch = self._output_format(dev, want, source_rate)
        if self._player:
            self._player.close()
        sd = _sd()
        self._player = Player(
            lambda cb: sd.OutputStream(samplerate=rate, channels=ch, dtype="float32",
                                       device=dev.index, latency="low", callback=cb),
            rate, channels=ch, clock=self._clock,
        )
        self._opened_for = want
        log.info("output: %s at %d Hz, %d ch (voice %d Hz)", dev.describe("output"), rate, ch, source_rate)

    def close_output(self) -> None:
        player, self._player = self._player, None
        self._opened_for = None
        if player is not None:
            player.close()

    # ---- control -------------------------------------------------------
    def abort(self):
        """Stop any recording/playback in progress (hang-up)."""
        self._abort.set()
        player = self._player
        if player is not None:
            player.clear()

    def clear_abort(self):
        self._abort.clear()

    @property
    def aborted(self) -> bool:
        return self._abort.is_set()

    def _wait(self, busy, poll_s: float = 0.005) -> None:
        while busy() and not self._abort.is_set():
            time.sleep(poll_s)

    # ---- capture -------------------------------------------------------
    def listen(self) -> np.ndarray | None:
        """Block until one utterance is captured.

        Returns int16 mono audio at ``sample_rate``, an empty array on
        no-speech timeout, or None if aborted.
        """
        sd = _sd()
        sr = self.cfg.sample_rate
        block = int(sr * FRAME_MS / 1000)
        frame_s = FRAME_MS / 1000
        p = self._player
        if p is not None and hasattr(p, "pending"):
            self._wait(lambda: p.pending() > 0)  # half-duplex: never listen over our own voice
        dev = self.input_device or self._resolve_input()
        # The earpiece keeps sounding for the output latency after the card takes the last sample,
        # and it bleeds into the handset mic: ignore mic audio captured before that, plus a margin.
        latency = 0.0
        if p is not None:
            latency = float(getattr(p, "latency", None) or getattr(getattr(p, "stream", None), "latency", 0.0) or 0.0)
        drained = getattr(p, "drained_at", None) if p is not None else None
        if drained is None:  # nothing played yet: hold off from the moment the mic opens, as before
            cutoff, holdoff = None, self.cfg.mic_holdoff_s + latency
        else:
            cutoff, holdoff = drained + latency + self.cfg.mic_holdoff_s, 0.0
        ep = Endpointer(self.cfg.vad_threshold_db, self.cfg.silence_to_end_s, sample_rate=sr, holdoff_s=holdoff)
        frames: queue.Queue[tuple[float, np.ndarray]] = queue.Queue()
        clock = self._clock

        def cb(indata, _n, _t, status):
            if status:
                log.debug("input status: %s", status)
            frames.put((clock(), indata[:, 0].copy()))

        waited = 0.0
        self.speech_end = self.endpoint = self.endpoint_decided = None
        with sd.InputStream(samplerate=sr, channels=1, dtype="int16", blocksize=block,
                            device=dev.index, callback=cb) as stream:
            in_latency = float(getattr(stream, "latency", 0.0) or 0.0)
            while not self._abort.is_set():
                try:
                    t, f = frames.get(timeout=0.2)
                except queue.Empty:
                    continue
                if cutoff is not None and t - frame_s - in_latency < cutoff:
                    done = False  # captured while the earpiece was still sounding
                else:
                    cutoff = None
                    done = ep.push(f)
                if ep.started and ep.loud:
                    self.speech_end = clock()
                if done:
                    break
                if not ep.started:
                    waited += frame_s
                    if waited >= self.cfg.no_speech_timeout_s:
                        return np.zeros(0, dtype=np.int16)
                elif len(ep.frames) * frame_s >= self.cfg.max_utterance_s:
                    break
            self.endpoint_decided = clock()
        if self._abort.is_set():
            return None
        self.endpoint = clock()
        return ep.audio()

    # ---- playback ------------------------------------------------------
    def enqueue(self, audio: np.ndarray, sample_rate: int) -> Chunk | None:
        """Queue audio behind whatever is playing and return at once (or after a short wait for room).

        Converts to the stream's rate (one band-limited resample), applies
        gain, clips. Returns a handle whose ``started_at`` is set when the
        card first takes these samples; None if nothing was queued.
        """
        if self._abort.is_set() or audio.size == 0:
            return None
        if self._player is None:
            self.open_output(sample_rate)
        p = self._player
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32) / 32768.0
        audio = np.clip(resample(audio, sample_rate, p.sample_rate) * self.cfg.output_gain, -1.0, 1.0)
        self._wait(lambda: p.queued() >= self.MAX_QUEUED)
        if self._abort.is_set():
            return None
        tok = p.enqueue(audio)
        if self._abort.is_set():  # hang-up raced with the enqueue: abort() may have cleared before it
            p.clear()
        return tok

    def drain(self) -> None:
        """Block until everything queued has been handed to the card (or hang-up, which drops it)."""
        p = self._player
        if p is None:
            return
        self._wait(lambda: p.pending() > 0)
        if self._abort.is_set():
            p.clear()

    def play(self, audio: np.ndarray, sample_rate: int, timer=None) -> None:
        """Play and block until it has been handed to the sound card (or hang-up)."""
        tok = self.enqueue(audio, sample_rate)
        if tok is None:
            return
        self.drain()
        if timer and tok.started_at is not None:
            timer.mark("audio_start", tok.started_at)  # the card started taking these samples

    def tone(self, kind: str) -> None:
        sr = 16000
        play = lambda a: self.play(a, sr)  # noqa: E731
        if kind == "dial" and self.cfg.dial_tone:
            play(dial_tone(0.7, sr))
        elif kind == "ringback" and self.cfg.dial_tone:
            play(ringback_tone(sr))
        elif kind == "ack":
            play(beep(660, 0.12, sr))
        elif kind == "wiped":
            for f in (880, 660, 440):
                play(beep(f, 0.18, sr))


def dial_tone(seconds: float, sr: int = 16000) -> np.ndarray:
    """North American precise dial tone: 350 Hz + 440 Hz."""
    t = np.arange(int(seconds * sr)) / sr
    wave = 0.18 * (np.sin(2 * np.pi * 350 * t) + np.sin(2 * np.pi * 440 * t))
    return _fade(wave.astype(np.float32), sr)


def ringback_tone(sr: int = 16000) -> np.ndarray:
    """Two short North American ringback bursts, separated by a pause."""
    t = np.arange(round(0.55 * sr)) / sr
    wave = 0.18 * (np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 480 * t))
    ring = _fade(wave.astype(np.float32), sr)
    pause = np.zeros(round(0.35 * sr), dtype=np.float32)
    return np.concatenate((ring, pause, ring))


def beep(freq: float, seconds: float, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return _fade((0.25 * np.sin(2 * np.pi * freq * t)).astype(np.float32), sr)


def _fade(x: np.ndarray, sr: int, ms: float = 15) -> np.ndarray:
    n = min(len(x) // 2, int(sr * ms / 1000))
    if n:
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return x


def list_devices() -> str:
    try:
        return str(_sd().query_devices())
    except Exception as e:  # noqa: BLE001
        return f"(audio unavailable: {e})"
