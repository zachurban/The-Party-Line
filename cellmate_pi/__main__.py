"""cellmate-pi: run the phone, or check the dial and the handset audio.

    cellmate-pi run              the phone (hook switch and dial on GPIO)
    cellmate-pi run --console    type u / h / 0-9 instead (no wiring needed)
    cellmate-pi gpio             print hook and dial events as they happen
    cellmate-pi audio            dial tone in the earpiece, then record and play back
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
import time

from .config import ConfigError, load

EX_CONFIG = 78  # systemd won't restart-loop on this


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cellmate-pi", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", help="default: config/pi.toml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run the phone")
    run.add_argument("--console", action="store_true", help="keyboard instead of hook switch and dial")
    sub.add_parser("gpio", help="print hook and dial events")
    au = sub.add_parser("audio", help="test the earpiece and mic")
    au.add_argument("--seconds", type=float, default=4.0)
    args = ap.parse_args(argv)

    try:
        cfg = load(args.config)
    except ConfigError as e:
        print(e, file=sys.stderr)
        return EX_CONFIG
    logging.basicConfig(level=cfg.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("websockets").setLevel(logging.WARNING)

    if args.cmd == "gpio":
        return check_gpio(cfg)
    if args.cmd == "audio":
        return asyncio.run(check_audio(cfg, args.seconds))
    return asyncio.run(run_phone(cfg, console=args.console))


async def run_phone(cfg, *, console: bool) -> int:
    from .audio import AudioIO
    from .gpio import ConsoleInputs, Event, GpioInputs
    from .personas import Directory
    from .phone import Phone
    from .privacy import LocalMemory

    memory = LocalMemory(cfg)
    store = None
    if cfg.chisme.enabled:
        from .chisme_engine import ChismeStore, party_line_names

        store = ChismeStore(cfg.path(cfg.memory.data_dir), party_line_names(cfg))
    directory = Directory(cfg, chisme_store=store)
    audio = AudioIO(cfg.audio)
    audio.open()
    from .volume import open_volume

    audio.volume = open_volume(cfg.audio, cfg.path(cfg.memory.data_dir))
    phone = Phone(cfg, audio, memory, directory)
    inputs_cls = ConsoleInputs if console else GpioInputs
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, phone.post, Event.QUIT)
    try:
        return await phone.run(lambda emit: inputs_cls(cfg.gpio, emit)) or 0
    finally:
        audio.close()


def check_gpio(cfg) -> int:
    from .gpio import Digit, GpioInputs

    def show(ev):
        label = f"DIAL {ev.value}" if isinstance(ev, Digit) else ev.name.replace("_", " ")
        print(f"{time.strftime('%H:%M:%S')}  {label}", flush=True)

    inputs = GpioInputs(cfg.gpio, show)
    inputs.start()
    print("Lift and replace the handset, and dial a few digits. Ctrl-C to stop.", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        inputs.close()
    return 0


async def check_audio(cfg, seconds: float) -> int:
    import numpy as np
    import sounddevice as sd

    from .audio import AudioIO

    print(sd.query_devices())
    audio = AudioIO(cfg.audio)
    audio.open()
    try:
        print("\nDial tone for two seconds: you should hear it in the earpiece.")
        audio.player.loop(audio.tones.dial())
        await asyncio.sleep(2)
        audio.player.clear()
        print(f"Recording {seconds:g} seconds: talk into the handset now.")
        q = audio.listen()
        blocks = []
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            blocks.append(await q.get())
        audio.stop_listening()
        rec = np.concatenate(blocks)
        peak = float(np.max(np.abs(rec))) if rec.size else 0.0
        print(f"Peak level {20 * np.log10(max(peak, 1e-6)):.1f} dBFS (speech is usually -30 to -6).")
        print("Playing it back.")
        audio.player.play(rec, tag="playback")
        await audio.player.drained()
        await asyncio.sleep(0.2)
    finally:
        audio.close()
    if audio.xruns:
        print(f"{audio.xruns} audio under/overruns were reported.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
