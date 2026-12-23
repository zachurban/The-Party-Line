"""Once a day: one off-screen telenovela development on the Party Line.

    .venv/bin/python -m cellmate_pi.daily_chisme            (what cellmate-chisme.timer runs at 7:00)
    .venv/bin/python -m cellmate_pi.daily_chisme --data-dir /tmp/x

Reads the latest three rumors and the relationships from chisme.db, asks
gpt-4o-mini (JSON mode) for one new feud, alliance or petty scandal between two
characters, stores it as an off-screen rumor (is_offscreen = 1) and updates the
relationship. Needs OPENAI_API_KEY (systemd loads it from /etc/cellmate/openai.env).
Only the characters and drama level are printed, never the gossip itself.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .chisme_engine import ChismeError, ChismeStore, Llm, openai_llm, party_line_names, run_daily
from .config import ConfigError, load

EX_CONFIG = 78


def run(cfg, data_dir: Path | None = None, llm: Llm | None = None) -> int:
    if cfg.memory.mode == "off" or not cfg.memory.send_prior:
        print("Memory restricted: the Party Line keeps no gossip.")
        return 0
    if llm is None and not cfg.api_key:
        print(f"{cfg.openai.api_key_env} is not set.", file=sys.stderr)
        return EX_CONFIG
    store = ChismeStore(data_dir or cfg.path(cfg.memory.data_dir), party_line_names(cfg))
    try:
        rumor = run_daily(store, llm=llm or openai_llm(cfg))
    except ChismeError:
        print("No off-screen drama today.", file=sys.stderr)
        return 1
    print(f"Off-screen drama between {rumor.source_character} and {rumor.implicated_char} "
          f"(drama {rumor.drama_level}).")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="daily_chisme", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", help="default: config/pi.toml")
    ap.add_argument("--data-dir", type=Path, help="default: the memory directory (var/)")
    args = ap.parse_args(argv)
    try:
        cfg = load(args.config)
    except ConfigError as e:
        print(e, file=sys.stderr)
        return EX_CONFIG
    if not cfg.chisme.enabled:
        print("[chisme] is not enabled in the config.")
        return 0
    return run(cfg, args.data_dir)


if __name__ == "__main__":
    sys.exit(main())
