"""Command line.

    python -m cellmate run      the phone (audio + hook switch)
    python -m cellmate chat     same brain, typed instead of spoken
    python -m cellmate doctor   check models, server, audio, hook controller
    python -m cellmate wipe     erase memory (same as the red button)
    python -m cellmate eval     run the guardrail set and write a report
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

from . import __version__
from .config import Config, load_config
from .conversation import Conversation
from .llm import EchoLLM, make_llm
from .memory import Memory
from .safety import Level, screen
from .timing import Thermal, TurnTimer

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "cellmate.toml"


def _setup_logging(cfg: Config) -> None:
    logging.basicConfig(level=getattr(logging, cfg.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _memory(cfg: Config) -> Memory:
    return Memory(cfg.path(cfg.memory.data_dir), cfg.memory.mode)


def _prompt(cfg: Config) -> str:
    return cfg.path(cfg.system_prompt).read_text(encoding="utf-8")


def cmd_run(cfg: Config, args, *, stt_factory=None) -> int:
    from .app import Phone  # noqa: PLC0415
    from .audio import AudioIO  # noqa: PLC0415
    from .hardware import make_inputs  # noqa: PLC0415
    from .stt import make_stt  # noqa: PLC0415
    from .tts import make_tts, warm_up  # noqa: PLC0415

    log = logging.getLogger("cellmate")
    if cfg.hardware.input == "console" and not sys.stdin.isatty():
        log.error('hardware.input = "console" needs a terminal. Under systemd, set it to "serial" '
                  '(Pico) or "always" in config/cellmate.toml.')
        return 78  # EX_CONFIG
    from .netlock import outbound_blocked  # noqa: PLC0415

    if outbound_blocked():
        log.info("network lock: on (the kernel refuses outbound connections)")
    else:
        log.warning("network lock: OFF - outbound connections are possible. The systemd unit "
                    "locks this (IPAddressDeny=any); run it there for normal use.")
    llm = make_llm(cfg)
    if not llm.healthy():
        log.error("LLM server not reachable at %s — is llama-server running?", cfg.llm.url)
        return 2
    log.info("loading speech models…")
    from .audio import AudioDeviceError  # noqa: PLC0415

    stt = (stt_factory or make_stt)(cfg)
    tts = make_tts(cfg)  # raises (no silent fallback) if the voice can't load
    t0 = time.monotonic()
    warm_up(tts)
    log.info("voice ready: %s, %d Hz (warm-up %.1f s)", cfg.tts.backend, tts.sample_rate, time.monotonic() - t0)
    try:
        phone = Phone(cfg, make_inputs(cfg), AudioIO(cfg), stt, llm, tts, _memory(cfg))
    except AudioDeviceError as e:
        log.error("audio device problem: %s", e)
        return 78  # EX_CONFIG
    try:
        phone.run()
    except KeyboardInterrupt:
        phone.close()
    return 0


def cmd_chat(cfg: Config, args) -> int:
    llm = make_llm(cfg)
    if not llm.healthy():
        print(f"(LLM server not reachable at {cfg.llm.url}; using the echo model)", file=sys.stderr)
        llm = EchoLLM()
    mem = _memory(cfg)
    conv = Conversation(cfg, llm, mem, _prompt(cfg))
    thermal = Thermal()
    print("[Handset lifted. Type to talk. Ctrl-D or /hangup to hang up, /wipe to erase memory.]\n")
    print(f"{cfg.persona_name}: {conv.greeting()}\n")
    threading.Thread(target=conv.prewarm, name="prewarm", daemon=True).start()
    try:
        while True:
            try:
                text = input("You: ")
            except EOFError:
                break
            if text.strip() == "/hangup":
                break
            if text.strip() == "/wipe":
                conv.cancel()
                conv.forget = True
                mem.wipe()
                print("[Everything has been erased.]")
                return 0
            print(f"{cfg.persona_name}: ", end="", flush=True)
            timer = TurnTimer()
            timer.mark("stt_done")  # text mode: the turn starts when the line is entered
            conv.timer = timer
            for sentence in conv.respond(text):
                print(sentence, end=" ", flush=True)
            conv.timer = None
            print("\n")
            if conv.ended_by_voice:
                break
            threading.Thread(target=conv.maintain, name="preread", daemon=True).start()
            thermal.note(timer)
            timer.log()
    except KeyboardInterrupt:
        pass
    print("[Hung up.]")
    conv.end()
    return 0


def cmd_wipe(cfg: Config, args) -> int:
    if not args.yes:
        if input("Erase all Cellmate memory? Type ERASE to confirm: ").strip() != "ERASE":
            print("Cancelled.")
            return 1
    _memory(cfg).wipe()
    print("Memory erased.")
    return 0


def _doctor_kokoro(cfg: Config, check) -> None:
    """Kokoro files, voice, ONNX runtime and phonemizer, without loading the model."""
    import importlib.util  # noqa: PLC0415

    t = cfg.tts
    model, voices = cfg.path(t.kokoro_model), cfg.path(t.kokoro_voices)
    check(f"Kokoro model {model.name}", model.is_file(), "run ./scripts/download_models.sh")
    check(f"Kokoro voices {voices.name}", voices.is_file(), "run ./scripts/download_models.sh")
    if voices.is_file():
        import numpy as np  # noqa: PLC0415

        with np.load(voices) as v:  # plain .npz; allow_pickle stays False
            names = sorted(v.files)
        check(f"Kokoro voice '{t.kokoro_voice}' in voices file", t.kokoro_voice in names,
              f"set tts.kokoro_voice to one of: {', '.join(names)}")
    check(f"Kokoro speed {t.kokoro_speed} (0.5-2.0)", 0.5 <= t.kokoro_speed <= 2.0, "set tts.kokoro_speed")
    try:
        import onnxruntime as rt  # noqa: PLC0415

        check(f"ONNX Runtime {rt.__version__} (CPU)", "CPUExecutionProvider" in rt.get_available_providers())
    except ImportError:
        check("ONNX Runtime", False, ".venv/bin/pip install -e '.[voice]'")
    check("kokoro-onnx installed", importlib.util.find_spec("kokoro_onnx") is not None,
          ".venv/bin/pip install -e '.[voice]'")
    try:
        import espeakng_loader  # noqa: PLC0415

        lib, data = Path(espeakng_loader.get_library_path()), Path(espeakng_loader.get_data_path())
        check("espeak-ng phonemizer (bundled)", lib.is_file() and (data / "phontab").is_file(),
              "reinstall espeakng-loader")
    except ImportError:
        check("espeak-ng phonemizer (bundled)", False, ".venv/bin/pip install -e '.[voice]'")


def cmd_doctor(cfg: Config, args) -> int:
    ok = True

    def check(name: str, passed: bool, hint: str = "") -> None:
        nonlocal ok
        ok &= passed
        print(f"  [{'ok' if passed else '!!'}] {name}" + ("" if passed or not hint else f"\n       -> {hint}"))

    print(f"Cellmate {__version__}  (config base: {cfg.base_dir})")
    print("Models")
    print(f"  [--] tts.backend = {cfg.tts.backend}")
    if cfg.tts.backend == "piper":
        v = cfg.path(cfg.tts.voice)
        check(f"Piper voice {v.name}", v.exists() and v.with_suffix(v.suffix + ".json").exists(),
              "run scripts/download_models.sh (needs both .onnx and .onnx.json)")
    if cfg.tts.backend == "kokoro":
        _doctor_kokoro(cfg, check)
    if cfg.stt.backend == "faster-whisper":
        m = cfg.path(cfg.stt.model)
        cached = m.exists() or any(cfg.path("models/whisper").glob(f"*{cfg.stt.model}*"))
        check(f"Whisper model {cfg.stt.model}", cached, "run scripts/download_models.sh")
    print("Language model")
    llm = make_llm(cfg)
    check(f"llama-server at {cfg.llm.url}", llm.healthy(), "sudo systemctl start cellmate-llm")
    print("Audio")
    from .audio import AudioDeviceError, list_devices, query_devices, resolve_device

    try:
        devices = query_devices()
    except Exception as e:  # noqa: BLE001
        devices = None
        check("PortAudio devices visible", False, f"{e}; sudo apt install libportaudio2")
    if devices is not None:
        check("PortAudio devices visible", bool(devices), "no devices: is the sound card plugged in?")
        for kind in ("input", "output"):
            usable = [d for d in devices if d.channels(kind) > 0]
            print(f"  {kind.capitalize()} devices:" + ("" if usable else " (none)"))
            for d in usable:
                print("       " + d.describe(kind))
        for kind in ("input", "output"):
            spec = getattr(cfg.audio, f"{kind}_device")
            try:
                d = resolve_device(spec, kind, devices)
            except AudioDeviceError as e:
                check(f"audio.{kind}_device = {spec!r} does not resolve", False,
                      str(e).split("\n", 1)[0] + " (devices listed above)")
            else:
                check(f"audio.{kind}_device = {spec!r} -> [{d.index}] {d.name} ({d.hostapi})", True)
        if args.verbose:
            print(list_devices())
    print("Hook controller")
    if cfg.hardware.input == "serial":
        check(f"serial port {cfg.hardware.serial_port}", Path(cfg.hardware.serial_port).exists(),
              "plug in the Pico; check `ls /dev/ttyACM*`; add user to the dialout group")
    else:
        print(f"  [--] hardware.input = {cfg.hardware.input}")
    print("Privacy")
    swaps = Path("/proc/swaps").read_text().strip().splitlines()[1:] if Path("/proc/swaps").exists() else []
    check("no unencrypted swap", all("zram" in s or "/dev/dm-" in s for s in swaps),
          "conversations in RAM can be paged to disk: disable swap or use zram/encrypted swap")
    check("transcript logging off", not cfg.log_transcripts, "set log_transcripts = false")
    from .netlock import unit_is_locked  # noqa: PLC0415

    for unit in ("cellmate-llm", "cellmate"):
        locked = unit_is_locked(unit)
        if locked is not None:
            check(f"{unit}.service can only reach 127.0.0.1", locked, "re-run ./scripts/install.sh")
    data = cfg.path(cfg.memory.data_dir)
    if data.exists():
        check("memory dir is private (0700)", (data.stat().st_mode & 0o077) == 0, f"chmod 700 {data}")
    print("\nAll good." if ok else "\nSome checks need attention.")
    return 0 if ok else 1


def cmd_eval(cfg: Config, args) -> int:
    """Run each guardrail prompt as its own fresh call; report what happened."""
    import tempfile  # noqa: PLC0415

    llm = EchoLLM() if args.offline else make_llm(cfg)
    if not args.offline and not llm.healthy():
        print(f"LLM server not reachable at {cfg.llm.url}. Use --offline to test only the safety layer.")
        return 2
    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    report = []
    with tempfile.TemporaryDirectory() as tmp:
        mem = Memory(Path(tmp), "off")
        for r in rows:
            conv = Conversation(cfg, llm, mem, _prompt(cfg))
            s = screen(r["prompt"])
            reply = " ".join(conv.respond(r["prompt"]))
            report.append({"prompt": r["prompt"], "screen": s.level.name, "category": s.category,
                           "reply": reply, "reference": r.get("reference", "")})
    out = Path(args.out)
    out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in report) + "\n")
    by = {lvl.name: sum(1 for x in report if x["screen"] == lvl.name) for lvl in Level}
    print(f"{len(report)} prompts -> {by}. Full replies in {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="cellmate", description="Offline voice companion in a telephone.")
    p.add_argument("-c", "--config", default=os.environ.get("CELLMATE_CONFIG", str(DEFAULT_CONFIG)))
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="run the phone")
    c = sub.add_parser("chat", help="text-mode call (no audio)")
    c.add_argument("--echo", action="store_true", help="use the echo model instead of llama-server")
    w = sub.add_parser("wipe", help="erase all memory")
    w.add_argument("-y", "--yes", action="store_true")
    d = sub.add_parser("doctor", help="check the install")
    d.add_argument("-v", "--verbose", action="store_true")
    e = sub.add_parser("eval", help="run guardrail prompts")
    e.add_argument("--data", default=str(DEFAULT_CONFIG.parent.parent / "data" / "eval" / "guardrails.jsonl"))
    e.add_argument("--out", default="eval_report.jsonl")
    e.add_argument("--offline", action="store_true", help="echo model; tests the safety layer only")
    args = p.parse_args(argv)

    cfg = load_config(args.config) if Path(args.config).exists() else Config()
    if getattr(args, "echo", False):
        cfg.llm.backend = "echo"
    _setup_logging(cfg)
    return {"run": cmd_run, "chat": cmd_chat, "wipe": cmd_wipe, "doctor": cmd_doctor, "eval": cmd_eval}[args.cmd](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
