"""TTS synthesis benchmark, alone and while llama-server is generating. Numbers only.

    .venv/bin/python scripts/bench_tts.py                                   # screening grid
    .venv/bin/python scripts/bench_tts.py --models fp32 --threads 2 --reps 30 --concurrent-only

For each model x intra-op thread count: synthesis time of a short and a typical
sentence (median, p95), audio duration, real-time factor, peak thread count of
this process during inference (to verify the session settings), and, when an
LLM generation runs at the same time, that generation's tokens/s. CPU package
temperature and new thermal-throttle events are reported per configuration.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cellmate.config import load_config
from cellmate.tts import KokoroTTS, warm_up

SHORT = "That sounds really hard."
TYPICAL = "It makes sense that you'd feel worn out after a week like that, so go easy on yourself tonight."
LLM_PROMPT = [{"role": "user", "content": "Tell me a long, gentle story about a lighthouse keeper and the sea."}]
MODELS = {"fp32": "models/kokoro/kokoro-v1.0.onnx", "int8": "models/kokoro/kokoro-v1.0.int8.onnx"}


def pctl(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def temp_c() -> float:
    for z in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if (z / "type").read_text().strip() == "x86_pkg_temp":
                return int((z / "temp").read_text()) / 1000
        except OSError:
            pass
    return float("nan")


def throttles() -> int:
    n = 0
    for f in Path("/sys/devices/system/cpu").glob("cpu*/thermal_throttle/*_throttle_count"):
        try:
            n += int(f.read_text())
        except (OSError, ValueError):
            pass
    return n


class LLMLoad:
    """Keeps llama-server generating; records each generation's tokens/s."""

    def __init__(self, url: str):
        self.url, self.rates, self._stop = url, [], threading.Event()

    def _run(self):
        with httpx.Client(timeout=300) as c:
            while not self._stop.is_set():
                r = c.post(f"{self.url}/v1/chat/completions",
                           json={"messages": LLM_PROMPT, "max_tokens": 96, "temperature": 0.7, "cache_prompt": True})
                t = r.json().get("timings", {})
                if t.get("predicted_n", 0) >= 32:
                    self.rates.append(float(t["predicted_per_second"]))

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        time.sleep(1.5)  # let the first generation get going
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(timeout=60)


class ThreadPeak:
    def __init__(self):
        self.peak, self._stop = 0, threading.Event()

    def _run(self):
        while not self._stop.wait(0.005):
            self.peak = max(self.peak, len(os.listdir("/proc/self/task")))

    def __enter__(self):
        self.peak = len(os.listdir("/proc/self/task"))
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()


def measure(tts, reps: int) -> dict:
    out = {}
    for name, text in (("short", SHORT), ("typical", TYPICAL)):
        times, dur = [], 0.0
        for _ in range(reps):
            t = time.perf_counter()
            y = tts.synthesize(text)
            times.append(time.perf_counter() - t)
            dur = len(y) / tts.sample_rate
        out[name] = {"median_ms": round(1000 * statistics.median(times)), "p95_ms": round(1000 * pctl(times, 0.95)),
                     "audio_s": round(dur, 2), "rtf": round(statistics.median(times) / dur, 3)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="fp32,int8")
    ap.add_argument("--threads", default="1,2,4")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--voice", default="am_adam")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--isolated-only", action="store_true")
    ap.add_argument("--concurrent-only", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--llm-url", default="", help="default: llm.url from the config")
    ap.add_argument("--cpus", default="", help="pin this process (TTS) to these CPUs, e.g. 3,7")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    cfg = load_config(ROOT / "config" / "cellmate.toml")
    url = a.llm_url or cfg.llm.url
    if a.cpus:
        os.sched_setaffinity(0, {int(c) for c in a.cpus.split(",")})
    if not a.isolated_only and httpx.get(f"{url}/health", timeout=3).status_code != 200:
        sys.exit("llama-server not reachable")
    out = open(a.out, "a") if a.out else None  # noqa: SIM115
    for m in a.models.split(","):
        for n in (int(x) for x in a.threads.split(",")):
            tts = KokoroTTS(str(cfg.path(MODELS[m])), str(cfg.path(cfg.tts.kokoro_voices)), a.voice, a.speed,
                            intra_op_threads=n, inter_op_threads=1, allow_spinning=False)
            o = tts.session.get_session_options()
            applied = {"intra": o.intra_op_num_threads, "inter": o.inter_op_num_threads,
                       "sequential": str(o.execution_mode).endswith("SEQUENTIAL"),
                       "graph_opt": str(o.graph_optimization_level).split(".")[-1],
                       "spin": o.get_session_config_entry("session.intra_op.allow_spinning")}
            warm_up(tts)
            for mode in ("isolated", "concurrent"):
                if (mode == "isolated" and a.concurrent_only) or (mode == "concurrent" and a.isolated_only):
                    continue
                th0, cpu0, t0 = throttles(), time.process_time(), time.perf_counter()
                with ThreadPeak() as tp:
                    if mode == "concurrent":
                        with LLMLoad(url) as load:
                            res = measure(tts, a.reps)
                        rates = load.rates
                    else:
                        res, rates = measure(tts, a.reps), []
                row = {"label": a.label, "cpus": a.cpus or "all", "model": m, "intra": n, "mode": mode, "voice": a.voice, "reps": a.reps, **res,
                       "llm_tok_s": round(statistics.median(rates), 2) if rates else None,
                       "process_threads_peak": tp.peak,
                       "tts_cpu_pct": round(100 * (time.process_time() - cpu0) / (time.perf_counter() - t0)),
                       "temp_c": temp_c(), "throttle_events": throttles() - th0, "applied": applied}
                line = json.dumps(row)
                print(line, flush=True)
                if out:
                    out.write(line + "\n")
                    out.flush()
            del tts
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
