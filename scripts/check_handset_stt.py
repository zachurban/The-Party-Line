"""Check live recognition of scripted phrases without recording speech or printing recognized text."""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cellmate.__main__ import _setup_logging, cmd_run  # noqa: E402
from cellmate.config import load_config  # noqa: E402
from cellmate.netlock import outbound_blocked  # noqa: E402
from cellmate.stt import format_scores, make_stt  # noqa: E402

QUESTIONS = {
    "bread": ("Why does bread rise?", "bread rise"),
    "leaves": ("Why do leaves change color?", "leaves change color"),
    "rainbow": ("How does a rainbow form?", "rainbow"),
    "detail": ("Can you explain that in more detail?", "more detail"),
    "kettle": ("Why does a kettle whistle?", "kettle whistle"),
    "moon": ("Why does the moon change shape?", "moon change shape"),
    "joke": ("Tell me a joke.", "tell me a joke"),
}
BASELINE_OPENING = "Begin with a short, meaningful, complete sentence, preferably four to eight words."
DIRECT_OPENING = (
    "For a factual question, state the main answer in a short first sentence, then explain how it works. "
    "For example: A kettle whistles because steam escapes. The steam makes the whistle vibrate. "
    "For other turns, start with a short, meaningful, complete sentence."
)


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z]+", text.lower())).replace("colour", "color")


def classify(heard: str) -> tuple[str, bool]:
    normalized = normalize(heard)
    for name, (exact, topic) in QUESTIONS.items():
        if f" {topic} " in f" {normalized} ":
            return name, normalized == normalize(exact)
    return ("unmatched" if heard else "dropped"), False


class ScriptedSTT:
    def __init__(self, cfg, *, compare_unmatched=False):
        self.recognizer = make_stt(cfg)
        self.comparison = (make_stt(replace(cfg, stt=replace(cfg.stt, model="small.en")))
                           if compare_unmatched else None)

    @property
    def last_drop(self):
        return self.recognizer.last_drop

    @property
    def last_scores(self):
        return self.recognizer.last_scores

    def transcribe(self, audio, sample_rate):
        started = time.monotonic()
        heard = self.recognizer.transcribe(audio, sample_rate)
        topic, exact = classify(heard)
        print(f"SCRIPTED STT: topic={topic} exact={exact}", flush=True)
        if self.comparison is not None and topic in {"unmatched", "dropped"}:
            ms = round(1000 * (time.monotonic() - started))
            print(f"SCRIPTED STT COMPARE base.en: topic={topic} elapsed_ms={ms}; "
                  f"{format_scores(self.last_scores)}", flush=True)
            started = time.monotonic()
            comparison = self.comparison.transcribe(audio, sample_rate)
            ms = round(1000 * (time.monotonic() - started))
            topic, exact = classify(comparison)
            print(f"SCRIPTED STT COMPARE small.en: topic={topic} exact={exact} elapsed_ms={ms}; "
                  f"{format_scores(self.comparison.last_scores)}", flush=True)
        return heard


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silence-to-end", type=float, metavar="SECONDS",
                        help="override the end-of-turn silence window for this test only")
    parser.add_argument("--model", choices=("base.en", "small.en"),
                        help="select a locally installed Whisper model for this test only")
    parser.add_argument("--list-questions", action="store_true", help="print the scripted questions and exit")
    parser.add_argument("--compare-unmatched", action="store_true",
                        help="check Base misses against Small using the same audio, without changing the reply")
    parser.add_argument("--direct-opening", action="store_true",
                        help="try a more direct first sentence for factual questions")
    args = parser.parse_args()
    if args.list_questions:
        for question, _ in QUESTIONS.values():
            print(question)
        return 0
    if args.silence_to_end is not None and not 0.0 < args.silence_to_end:
        parser.error("--silence-to-end must be positive")
    if not outbound_blocked():
        raise SystemExit("Loopback isolation check failed")
    cfg = load_config(ROOT / "config" / "cellmate.toml")
    cfg.hardware.input = "console"
    cfg.memory.mode = "off"
    cfg.log_transcripts = False
    if args.silence_to_end is not None:
        cfg.audio.silence_to_end_s = args.silence_to_end
    if args.model is not None:
        cfg.stt.model = args.model
    if args.compare_unmatched and cfg.stt.model != "base.en":
        parser.error("--compare-unmatched requires --model base.en")
    stt_factory = partial(ScriptedSTT, compare_unmatched=args.compare_unmatched)
    _setup_logging(cfg)
    if not args.direct_opening:
        return cmd_run(cfg, None, stt_factory=stt_factory)
    prompt = cfg.path(cfg.system_prompt).read_text(encoding="utf-8")
    if BASELINE_OPENING not in prompt:
        parser.error("the current system prompt no longer matches the direct-opening trial")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "system_prompt.md"
        path.write_text(prompt.replace(BASELINE_OPENING, DIRECT_OPENING, 1), encoding="utf-8")
        return cmd_run(replace(cfg, system_prompt=str(path)), None, stt_factory=stt_factory)


if __name__ == "__main__":
    raise SystemExit(main())
