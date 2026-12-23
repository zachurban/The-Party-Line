# The Party Line (Cellmate): notes for Claude Code

A voice companion inside a rotary phone. The main build runs on a Raspberry Pi
Zero 2 W (`cellmate_pi/`) and uses the OpenAI Realtime API. The offline Intel NUC
build (`cellmate/`) is the backup design. Read README.md and docs/PI.md first; for
the NUC, read docs/NUC.md and docs/HARDWARE.md.

Check which machine you are on before running anything (`uname -m`, and
`cat /proc/device-tree/model` on a Pi).

## Bringing up the Pi (verify each step before moving on)

1. **Install.** `./scripts/pi_install.sh` uses sudo and asks for the OpenAI API
   key. The human types both; never ask for the key in chat or print it.
2. **Audio.** `.venv/bin/cellmate-pi audio`: dial tone, then record and play back.
3. **Hook and dial.** `.venv/bin/cellmate-pi gpio` while the human lifts the
   handset and dials.
4. **Service.** `sudo systemctl enable --now cellmate-pi`, then
   `journalctl -u cellmate-pi -f`.

The Pi has 512 MB of RAM. Use the apt packages the installer picks for numpy and
cryptography rather than building them. Run the full tests on another computer.

## Tests

```sh
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,pi]" pyserial
.venv/bin/pytest -q
```

## Rules

- Never commit `models/`, `var/`, `vendor/`, eval reports, API keys, Wi-Fi details or
  recordings of people. The synthesized clips in `assets/operator/` are the only audio.
- Never print or copy the contents of `var/` (encrypted memory and its key).
- Never log the words of a call. Never commit `log_transcripts = true`.
- Changes under `cellmate/memory.py` and `cellmate/safety.py` affect both builds.
- Keep the safety layer deterministic and tested. Every pattern change gets a test in
  `tests/test_safety.py`: one that should trigger and, where relevant, one that shouldn't.
- Push only when the human agrees.
