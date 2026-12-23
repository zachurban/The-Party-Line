"""End-to-end turn benchmark on the real pipeline: endpointer -> STT -> LLM -> TTS -> handset.

Recordings (NN.wav, 16 kHz mono; e.g. from scripts/record_voice_samples.sh) are fed to
the endpointer frame by frame in real time, as the microphone would, so the end-of-turn
wait is real. Replies play through the configured output device. Memory is off; nothing
is saved. Prints/writes numbers only, never words.

    .venv/bin/python scripts/bench_pipeline.py /dev/shm/cellmate-voice --turns 24 --out /dev/shm/bench.jsonl
    .venv/bin/python scripts/bench_pipeline.py ... --set tts.backend=piper   # override any config key
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cellmate.app import Speaker  # noqa: E402
from cellmate.audio import FRAME_MS, AudioIO, Endpointer  # noqa: E402
from cellmate.config import load_config  # noqa: E402
from cellmate.conversation import Conversation  # noqa: E402
from cellmate.llm import make_llm  # noqa: E402
from cellmate.memory import Memory  # noqa: E402
from cellmate.stt import make_stt  # noqa: E402
from cellmate.timing import Thermal, TurnTimer  # noqa: E402
from cellmate.tts import make_tts, warm_up  # noqa: E402


def pctl(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


class ReplayMic:
    """Stands in for AudioIO.listen(): feeds a recording through the real endpointer in real time."""

    def __init__(self, cfg, audio: AudioIO):
        self.cfg, self.audio = cfg, audio

    def listen(self, x: np.ndarray) -> np.ndarray:
        a = self.cfg.audio
        tail = float(getattr(self.audio._player.stream, "latency", 0.0) or 0.0) if self.audio._player else 0.0
        ep = Endpointer(a.vad_threshold_db, a.silence_to_end_s, sample_rate=16000, holdoff_s=a.mic_holdoff_s + tail)
        n = 16000 * FRAME_MS // 1000
        t0 = time.monotonic()
        self.audio.speech_end = self.audio.endpoint = None
        for k, i in enumerate(range(0, len(x) - n + 1, n)):
            target = t0 + (k + 1) * FRAME_MS / 1000  # a frame is available once it has been "spoken"
            time.sleep(max(0.0, target - time.monotonic()))
            done = ep.push(x[i:i + n])
            if ep.started and ep.loud:
                self.audio.speech_end = time.monotonic()
            if done:
                break
        self.audio.endpoint = time.monotonic()
        return ep.audio()


class Sampler:
    """CPU (per process), RSS and temperature while a turn runs."""

    def __init__(self, pids: dict[str, int]):
        self.pids, self.samples, self._stop = pids, [], threading.Event()
        self.hz = os.sysconf("SC_CLK_TCK")

    @staticmethod
    def _cpu(pid):
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(f[11]) + int(f[12])

    @staticmethod
    def _rss_mb(pid):
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
        return 0.0

    @staticmethod
    def temp_c():
        temps = []
        for z in Path("/sys/class/thermal").glob("thermal_zone*"):
            try:
                if "pkg" in (z / "type").read_text() or "x86" in (z / "type").read_text():
                    temps.append(int((z / "temp").read_text()) / 1000)
            except OSError:
                pass
        return max(temps) if temps else float("nan")

    @staticmethod
    def throttles():
        total = 0
        for f in Path("/sys/devices/system/cpu").glob("cpu*/thermal_throttle/*_throttle_count"):
            try:
                total += int(f.read_text())
            except (OSError, ValueError):
                pass
        return total

    def start(self):
        self._t0 = time.monotonic()
        self._c0 = {k: self._cpu(p) for k, p in self.pids.items()}
        self._th0 = self.throttles()
        self.temps, self.rss = [], {k: 0.0 for k in self.pids}
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self._stop.wait(0.25):
            self.temps.append(self.temp_c())
            for k, p in self.pids.items():
                self.rss[k] = max(self.rss[k], self._rss_mb(p))

    def stop(self) -> dict:
        self._stop.set()
        dt = time.monotonic() - self._t0
        out = {f"cpu_{k}_pct": round(100 * (self._cpu(p) - self._c0[k]) / self.hz / dt) for k, p in self.pids.items()}
        out.update({f"rss_{k}_mb": round(v) for k, v in self.rss.items()})
        out["temp_max_c"] = max(self.temps) if self.temps else self.temp_c()
        out["throttle_events"] = self.throttles() - self._th0
        self._stop = threading.Event()
        return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav_dir")
    ap.add_argument("--turns", type=int, default=16)
    ap.add_argument("--turns-per-call", type=int, default=4)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--set", action="append", default=[], help="override config, e.g. tts.backend=piper")
    a = ap.parse_args()

    cfg = load_config(ROOT / "config" / "cellmate.toml")
    for kv in a.set:
        key, val = kv.split("=", 1)
        sect, name = key.split(".", 1)
        cur = getattr(getattr(cfg, sect), name)
        setattr(getattr(cfg, sect), name, type(cur)(val) if cur is not None and not isinstance(cur, bool)
                else (val.lower() == "true" if isinstance(cur, bool) else val))
    cfg.memory.mode = "off"
    clips = [np.frombuffer(wave.open(str(w)).readframes(10**8), np.int16) for w in sorted(Path(a.wav_dir).glob("*.wav"))]
    if not clips:
        sys.exit("no recordings")

    llm = make_llm(cfg)
    if not llm.healthy():
        sys.exit("llama-server not reachable")
    stt, tts = make_stt(cfg), make_tts(cfg)
    warm_up(tts)
    audio = AudioIO(cfg)
    audio.open_output(tts.sample_rate)

    # Count playback underruns and empty callbacks inside a reply (benchmark-only wrapper).
    p = audio._player
    # "gap_ms": time the card was fed silence *inside* a reply, after its first audio and before
    # its last (the speaker's deliberate sentence pause is real audio, so it doesn't count).
    stats = {"underruns": 0, "in_reply": False, "started": False, "gap_frames": 0, "pending_gap": 0}
    orig = p._callback

    def cb(outdata, frames, t, status):
        if status and getattr(status, "output_underflow", False):
            stats["underruns"] += 1
        before = p.pending()
        orig(outdata, frames, t, status)
        if stats["in_reply"]:
            if before > 0:
                stats["started"] = True
                stats["gap_frames"] += stats["pending_gap"]  # silence followed by more audio: a real gap
                stats["pending_gap"] = 0
            if stats["started"]:
                stats["pending_gap"] += frames - min(before, frames)

    p._callback = cb
    p.stream.close()
    import sounddevice as sd  # noqa: PLC0415

    p.stream = sd.OutputStream(samplerate=p.sample_rate, channels=p.channels, dtype="float32",
                               device=audio.output_device.index, latency="low", callback=cb)
    p.stream.start()

    speaker = Speaker(tts, audio, cfg.tts.sentence_gap_s)
    mic = ReplayMic(cfg, audio)
    prompt = cfg.path(cfg.system_prompt).read_text(encoding="utf-8")
    port = cfg.llm.url.rsplit(":", 1)[-1].strip("/")
    llama_pid = int(os.popen(f"pgrep -f 'llama-server.*--port {port}( |$)' | head -1").read().strip() or 0)
    sampler = Sampler({"cellmate": os.getpid(), **({"llama": llama_pid} if llama_pid else {})})
    rows = []
    out = open(a.out, "a") if a.out else None
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        mem = Memory(Path(tmp), "off")
        conv = None
        preread = None
        thermal = Thermal()
        for turn in range(a.turns):
            if turn % a.turns_per_call == 0:
                if conv:  # Start each replay call from a quiescent, warmed cache.
                    conv.cancel()
                    if preread:
                        preread.join()
                    conv.end()
                conv = Conversation(cfg, llm, mem, prompt)
                conv.prewarm()  # the phone warms during dial tone + greeting
            x = clips[turn % len(clips)]
            sampler.start()
            utt = mic.listen(x)
            timer = TurnTimer()
            if audio.speech_end is not None:
                timer.mark("speech_end", audio.speech_end)
            timer.mark("endpoint", audio.endpoint)
            text = stt.transcribe(utt, 16000)
            timer.mark("stt_done")
            stats.update(underruns=0, in_reply=True, started=False, gap_frames=0, pending_gap=0)
            t_reply = time.monotonic()
            if text:
                conv.timer = timer
                speaker.say(conv.respond(text), timer)
                conv.timer = None
            stats["in_reply"] = False
            if text:
                preread = threading.Thread(target=conv.maintain, daemon=True)
                preread.start()
            thermal.note(timer)
            outcome = "audio" if "audio_start" in timer.marks else "no_audio" if text else "stt_drop"
            rate = getattr(llm, "last_timings", {}).get("predicted_per_second") if "first_token" in timer.marks else None
            row = {"label": a.label, "turn": turn, "outcome": outcome, **timer.stages_ms(), **timer.extra,
                   "reply_s": round(time.monotonic() - t_reply, 2),
                   "underruns": stats["underruns"], "gap_ms": round(1000 * stats["gap_frames"] / p.sample_rate),
                   **sampler.stop()}
            if rate is not None:
                row["llm_tok_s"] = round(float(rate), 2)
            rows.append(row)
            line = json.dumps(row)
            print(line, flush=True)
            if out:
                out.write(line + "\n")
                out.flush()
        if conv:
            conv.end()
    p.close()

    def show(k):
        v = [r[k] for r in rows if k in r]
        return f"{k}: median {statistics.median(v):.0f}  p95 {pctl(v, 0.95):.0f}" if v else f"{k}: n/a"

    outcomes = ", ".join(f"{name}={sum(r['outcome'] == name for r in rows)}"
                         for name in ("audio", "no_audio", "stt_drop"))
    print(f"\n{a.label or 'run'}: {len(rows)} turns ({outcomes})")
    for k in ("eos_wait", "stt", "ttft", "first_sentence", "first_tts", "audio_start", "total", "llm_tok_s",
              "total_to_dac", "reply_playback", "prompt_n", "prompt_ms", "underruns", "gap_ms",
              "cpu_cellmate_pct", "cpu_llama_pct", "temp_max_c"):
        print("  " + show(k))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
