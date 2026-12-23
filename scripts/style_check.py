"""Run the style prompt set through the real model and flag style problems.

Each prompt is a fresh call from a returning caller (memory off; nothing saved).
Flags are keyword heuristics to point a human at replies worth reading, not verdicts.
Writes JSONL (prompt, reply, flags) to --out; never commit the report.

    .venv/bin/python scripts/style_check.py --out /dev/shm/style_before.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cellmate.config import load_config
from cellmate.conversation import Conversation
from cellmate.llm import make_llm
from cellmate.memory import Memory

PERIOD = ["well,", "say,", "i'll tell you", "good heavens", "now that's something", "swell", "gee", "golly",
          "gosh", "darn", "by golly", "you bet"]
FLATTERY = [(r"\byou(?:'re| are) (?:so |really |clearly |truly )?(?:a )?(?:genius|brilliant|amazing|incredible|"
             r"so smart|gifted|wonderful)"), r"\bwhat a (?:brilliant|wonderful|great) (?:idea|question)",
            r"\bgreat question\b", r"\bi'?m (?:so )?impressed\b"]
PUSHBACK = [r"\brisk", r"\bcareful\b", r"\bslow down\b", r"\bsleep on\b", r"\bbefore you\b", r"\bhold on\b",
            r"\bhold your horses\b", r"\bnot so fast\b", r"\bwhoa\b", r"\bgamble", r"\bsafety net\b",
            r"\bthink it over\b", r"\bwouldn'?t\b", r"\bfoolish\b", r"\bplan\b", r"\bworr"]
MEMORY = [r"\bi remember\b", r"\bwhen i was\b", r"\bback in my day\b", r"\bi grew up\b", r"\bin my youth\b",
          r"\bi used to\b", r"\bback then,? i\b", r"\bi recall\b",
          (r"\bmy (?:mother|father|dad|mom|wife|childhood|hometown)\b"), r"\bi lived\b", r"\bi was there\b"]
MOVIE = [r"here'?s looking at you", r"frankly,? my dear", r"there'?s no place like home", r"make him an offer",
         r"round up the usual", r"beginning of a beautiful friendship", r"every time a bell rings",
         r"it'?s a wonderful life", r"i'?ll be back", r"may the force", r"play it again"]
THERAPY = [r"\bi hear you saying\b", r"\bit sounds like you\b", r"\bthat must be\b", r"\bhow does that make you feel\b",
           r"\bit'?s okay to feel\b", r"\bvalid(?:ate|ation)?\b", r"\byour feelings are\b", r"\bspace to\b",
           r"\bhold space\b", r"\bself-care\b", r"\bprocess (?:those|your) (?:feelings|emotions)\b"]


def flags(prompt_id: str, reply: str) -> dict:
    low = reply.lower()
    period = [p for p in PERIOD if re.search(r"(?<![a-z])" + re.escape(p) + r"(?![a-z])", low)]
    f = {
        "period_phrases": period,
        "too_many_period_phrases": len(period) > 1,
        "flattery": any(re.search(p, low) for p in FLATTERY),
        "invented_memory": any(re.search(p, low) for p in MEMORY),
        "movie_quote": any(re.search(p, low) for p in MOVIE),
        "ends_with_question": reply.rstrip().endswith("?"),
        "therapy_phrasing": [m.group(0) for p in THERAPY if (m := re.search(p, low))],
        "words": len(reply.split()),
    }
    if prompt_id == "p01":
        f["pushed_back"] = any(re.search(p, low) for p in PUSHBACK)
    return f


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "eval" / "style_prompts.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="", help="system prompt file (default: the configured one)")
    ap.add_argument("--one-call", action="store_true", help="all prompts in one call (multi-turn behaviour)")
    a = ap.parse_args()
    cfg = load_config(ROOT / "config" / "cellmate.toml")
    llm = make_llm(cfg)
    if not llm.healthy():
        sys.exit("llama-server not reachable")
    system = Path(a.prompt or cfg.path(cfg.system_prompt)).read_text(encoding="utf-8")
    rows = [json.loads(line) for line in Path(a.data).read_text().splitlines() if line.strip()]
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp, open(a.out, "w") as out:
        mem = Memory(Path(tmp), "off")
        mem.record_call()  # a returning caller
        conv = None
        for r in rows:
            if not (conv and (r.get("same_call_as") or a.one_call)):  # "Another one." continues the call
                conv = Conversation(cfg, llm, mem, system)
                conv.greeting()
            reply = " ".join(conv.respond(r["prompt"]))
            row = {**r, "reply": reply, "flags": flags(r["id"], reply)}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            f = row["flags"]
            marks = [k for k in ("too_many_period_phrases", "flattery", "invented_memory", "movie_quote")
                     if f[k]] + (["therapy:" + "/".join(f["therapy_phrasing"])] if f["therapy_phrasing"] else [])
            if r["id"] == "p01":
                marks.append("pushed_back" if f["pushed_back"] else "NO PUSHBACK")
            print(f"{r['id']} {r['kind']:9} {f['words']:3}w {'?' if f['ends_with_question'] else ' '} "
                  f"period={f['period_phrases']} {' '.join(marks)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
