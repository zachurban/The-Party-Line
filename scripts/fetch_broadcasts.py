"""Put the Time Line's old broadcasts on this phone (needs ffmpeg: sudo apt-get install ffmpeg).

    python scripts/fetch_broadcasts.py                 every year pack that names one
    python scripts/fetch_broadcasts.py 1945            just that year
    python scripts/fetch_broadcasts.py 1945 --start 95 try another spot in the recording

Clips go to var/timeline/<year>.wav, which is never committed: most US recordings from
1923 on are still under copyright, so the repository carries only where to find them.
Listen to each clip before students do.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cellmate_pi.config import load
from cellmate_pi.timeline import MAX_BROADCAST_S, PACKS, load_packs

FILTERS = "highpass=f=150,lowpass=f=5000,loudnorm=I=-20:TP=-3,afade=t=in:d=0.4"


def url(broadcast: dict) -> str:
    return f"https://archive.org/download/{quote(broadcast['item'])}/{quote(broadcast['file'])}"


def fetch(source: str, start: float, seconds: float, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.stem + ".part.wav")
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", str(start), "-t", str(seconds), "-i", source,
                        "-vn", "-af", FILTERS, "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(part)], check=True)
        if part.stat().st_size < 24000:
            raise ValueError("nothing there; is --start past the end of the recording?")
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("year", type=int, nargs="?")
    ap.add_argument("--start", type=float, help="seconds into the recording (default: the pack's start_s)")
    ap.add_argument("--from-file", help="use a recording you already have instead of downloading")
    args = ap.parse_args()
    if (args.start is not None or args.from_file) and args.year is None:
        ap.error("--start and --from-file need a year")
    cfg = load()
    packs = load_packs(cfg.path(PACKS))
    if args.year is not None and args.year not in packs:
        ap.error(f"no year pack for {args.year}")
    failed = False
    for year, pack in packs.items():
        b = pack.broadcast
        if args.year not in (None, year) or not b:
            continue
        out = cfg.path(cfg.memory.data_dir) / "timeline" / f"{year}.wav"
        start = args.start if args.start is not None else b.get("start_s", 0)
        try:
            fetch(args.from_file or url(b), start, min(MAX_BROADCAST_S, b.get("seconds", 26)), out)
        except FileNotFoundError:
            print("ffmpeg isn't installed: sudo apt-get install ffmpeg", file=sys.stderr)
            return 1
        except (subprocess.CalledProcessError, OSError, ValueError) as e:
            print(f"{year}: couldn't get the broadcast ({e})", file=sys.stderr)
            failed = True
            continue
        print(f"{year}: {out}\n      {b.get('credit', '')}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
