#!/usr/bin/env python3
"""Try the Chisme Engine without the phone: no hook switch, dial or handset needed.

    .venv/bin/python scripts/test_chisme.py           offline: canned gpt-4o-mini replies
    .venv/bin/python scripts/test_chisme.py --live    real gpt-4o-mini (needs OPENAI_API_KEY)

Seeds a sample call transcript, runs extract_chisme(), runs the daily
off-screen drama (daily_chisme.py), then prints the prompt injections for Mabel
(dial 2) and Crossed Wires (dial 8). Always uses a throwaway database unless
--data-dir is given, so the phone's own gossip in var/ is never touched.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

from cellmate.memory import Memory
from cellmate_pi import daily_chisme
from cellmate_pi.chisme_engine import ChismeStore, extract_chisme, openai_llm, party_line_names
from cellmate_pi.config import load
from cellmate_pi.personas import Directory

SAMPLE_CALL = [
    ("Cellmate", "Well, hello there, friend. How's life treating you?"),
    ("Caller", "Oh, fine. I burned the toast twice this morning, can you believe it? The new toaster is a menace."),
    ("Cellmate", "Twice! That toaster's got a vendetta. Where'd you even get it?"),
    ("Caller", "Frank swore it was the best one at the hardware store. Then I had cold cereal."),
    ("Cellmate", "Cold cereal, the breakfast of the defeated. Next time, keep an eye on it."),
]

CANNED_EXTRACT = {
    "raw_fact": "The caller burned the toast twice on a new toaster Frank recommended.",
    "novella_spin": "Did you hear? A certain someone burned their toast TWICE in one morning, and the whispers say Frank "
                    "sold them that cursed toaster on purpose!",
    "implicated_char": "Frank", "drama_level": 6, "mutated_from": None,
    "relationship": {"char_a": "Frank", "char_b": "Mabel", "status": "suspicious",
                     "reason": "Mabel thinks Frank is sabotaging breakfast to send customers to her rival diner"},
}
CANNED_DAILY = {
    "source_character": "Reginald", "implicated_char": "Sgt. Briggs",
    "raw_fact": "Reginald saw Sergeant Briggs leave the church bake sale with two pies.",
    "novella_spin": "Reginald nearly fainted: the Sergeant marched out of the bake sale with TWO pies and "
                    "only paid for one. A scandal of the first order!",
    "drama_level": 8,
    "relationship": {"char_a": "Reginald", "char_b": "Sgt. Briggs", "status": "feuding",
                     "reason": "the great pie heist at the church bake sale"},
}


def canned_llm(messages: list[dict]) -> dict:
    """Stands in for gpt-4o-mini: the daily prompt gets the off-screen reply, everything else the rumor."""
    return CANNED_DAILY if "off-screen" in messages[0]["content"] else CANNED_EXTRACT


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="call the real gpt-4o-mini (costs a fraction of a cent)")
    ap.add_argument("--data-dir", type=Path, help="where chisme.db goes (default: a temporary directory)")
    ap.add_argument("-c", "--config", help="default: config/pi.toml")
    args = ap.parse_args(argv)

    cfg = load(args.config)
    if args.live and not cfg.api_key:
        print(f"--live needs {cfg.openai.api_key_env}. On the Pi:\n"
              "  set -a; . <(sudo cat /etc/cellmate/openai.env); set +a", file=sys.stderr)
        return 2
    llm = openai_llm(cfg) if args.live else canned_llm
    tmp = None if args.data_dir else tempfile.TemporaryDirectory(prefix="chisme-test-")
    data_dir = args.data_dir or Path(tmp.name)
    print(f"Using {data_dir / 'chisme.db'} ({'live gpt-4o-mini' if args.live else 'canned replies, offline'})")

    store = ChismeStore(data_dir, party_line_names(cfg))
    memory = Memory(data_dir / "memory", "summaries")
    directory = Directory(cfg, random.Random(7), chisme_store=store)

    section("1. A finished call with Cellmate -> extract_chisme()")
    for who, words in SAMPLE_CALL:
        print(f"  {who}: {words}")
    rumor = extract_chisme(store, SAMPLE_CALL, source_character="Cellmate", llm=llm)
    print("\nNew rumor:" if rumor else "\nNo rumor (nothing mundane and harmless to twist).")
    if rumor:
        print(json.dumps(rumor.__dict__, indent=2))

    section("2. The 7:00 AM job -> daily_chisme.py")
    code = daily_chisme.run(cfg, data_dir, llm)
    for r in store.relationships():
        print(f"  relationship: {r.char_a} / {r.char_b}: {r.status} ({r.reason})")

    section("3. Dial 2 -> Mabel's ## CURRENT PARTY LINE CHISME injection")
    mabel = directory.persona(2, memory)
    block = mabel.instructions.split("## CURRENT PARTY LINE CHISME", 1)
    print("## CURRENT PARTY LINE CHISME" + block[1] if len(block) == 2 else "(Mabel has no unheard gossip)")
    print(f"\n(rumors handed to Mabel: {list(mabel.chisme_ids)}, now marked as heard by her)")

    section("4. Dial 8 -> Crossed Wires session instructions")
    crossed = directory.persona(8, memory)
    print(f"Scene: {crossed.scene_pair[0]} vs {crossed.scene_pair[1]}, voice {crossed.voice}, "
          f"opens immediately, up to {crossed.scene_turns} more rounds while you stay silent\n")
    print(crossed.instructions)

    section("Rumors in the database now")
    for r in reversed(store.recent_rumors(10)):
        where = "off-screen" if r.is_offscreen else f"from a call with {r.source_character}"
        print(f"  #{r.id} drama {r.drama_level}, {where}, heard by {', '.join(r.heard_by)}")
    if tmp:
        tmp.cleanup()
    return code


if __name__ == "__main__":
    sys.exit(main())
