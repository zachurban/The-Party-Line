"""Benchmark faster-whisper models on your own recordings: speed and word error rate.

Each NN.wav (16 kHz mono) needs an NN.txt with what was said. Recordings are
first trimmed the way the phone's endpointer would (speech + trailing
silence), so timings match a real turn. Prints numbers only.

    .venv/bin/python scripts/bench_stt.py /dev/shm/cellmate-voice
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cellmate.audio import FRAME_MS, Endpointer
from cellmate.config import load_config

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = {
    "old (vad on, timestamps)": {"vad_filter": True, "without_timestamps": False},
    "new (vad off, no timestamps)": {"vad_filter": False, "without_timestamps": True},
}


def words(s: str) -> list[str]:
    s = s.lower().replace("'", "")
    return re.sub(r"[^a-z0-9 ]+", " ", s).split()


def edits(a: list[str], b: list[str]) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def endpoint(x: np.ndarray, cfg) -> np.ndarray:
    ep = Endpointer(cfg.audio.vad_threshold_db, cfg.audio.silence_to_end_s)
    n = 16000 * FRAME_MS // 1000
    for i in range(0, len(x) - n + 1, n):
        if ep.push(x[i:i + n]):
            break
    return ep.audio() if ep.started else x


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--models", default="small.en,base.en,distil-small.en")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--repeat", type=int, default=2)
    a = ap.parse_args()
    from faster_whisper import WhisperModel

    cfg = load_config(ROOT / "config" / "cellmate.toml")
    clips = []
    for wav in sorted(Path(a.dir).glob("*.wav")):
        with wave.open(str(wav)) as w:
            assert w.getframerate() == 16000 and w.getnchannels() == 1, f"{wav.name}: need 16 kHz mono"
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        clips.append((endpoint(x, cfg), wav.with_suffix(".txt").read_text().strip()))
    if not clips:
        sys.exit("no .wav files found")
    audio_s = sum(len(x) for x, _ in clips) / 16000
    print(f"{len(clips)} clips, {audio_s:.1f} s of speech after endpointing, {a.threads} threads\n")
    print(f"{'model':16} {'settings':30} {'median ms':>9} {'max ms':>7} {'RTF':>5} {'WER':>6}")
    for name in a.models.split(","):
        m = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=a.threads,
                         download_root=str(ROOT / "models" / "whisper"))
        m.transcribe(np.zeros(16000, np.float32), language="en")  # warm-up
        for label, kw in SETTINGS.items():
            times, errs, n_words = [], 0, 0
            for x, ref in clips:
                f = x.astype(np.float32) / 32768.0
                for r in range(a.repeat):
                    t = time.monotonic()
                    segs, _ = m.transcribe(f, language="en", beam_size=1, condition_on_previous_text=False,
                                           no_speech_threshold=0.6, **kw)
                    text = " ".join(s.text.strip() for s in segs)
                    times.append(time.monotonic() - t)
                    if r == 0:
                        errs += edits(words(ref), words(text))
                        n_words += len(words(ref))
            per_clip = [statistics.mean(times[i:i + a.repeat]) for i in range(0, len(times), a.repeat)]
            rtf = sum(per_clip) / audio_s
            print(f"{name:16} {label:30} {statistics.median(per_clip) * 1000:9.0f} "
                  f"{max(per_clip) * 1000:7.0f} {rtf:5.2f} {errs / max(1, n_words):6.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
