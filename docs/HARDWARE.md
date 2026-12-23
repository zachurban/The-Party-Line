# Building the phone

The telephone becomes a USB peripheral: inside its base sit a small USB hub, a
USB sound card, and a Raspberry Pi Pico. One USB cable runs out to the NUC,
which sits behind or under the desk. (A NUC rarely fits inside a desk-phone
base once you account for airflow; keeping it outside also keeps the phone
cool and quiet.)

```
┌──────────── phone base ────────────┐
│ handset ─ earpiece ─┐              │
│          electret ──┤ USB sound    │
│                     │ card ───┐    │
│ hook switch ─┐      └─────────┤    │        ┌─────────┐
│ wipe button ─┤ Pico ──────────┤ USB├────────┤  NUC    │
│              └────────────────┘ hub│        └─────────┘
└────────────────────────────────────┘
```

## Parts

| Part | Notes | Approx. |
|---|---|---|
| Intel NUC (or any x86 mini PC) | 11th-gen Core i5 or newer, **16 GB RAM** recommended (8 GB works with the 4B model), 256 GB+ SSD | used, $150–300 |
| Vintage desk phone | Western Electric 500/2500 or similar. Rotary or touch-tone; the dial isn't used yet | $20–60 |
| USB sound card with mic input | Any cheap USB adapter with separate mic and headphone jacks. The mic jack supplies the small bias voltage an electret needs | $8–15 |
| Electret microphone capsule | 6–10 mm, 2-wire. Replaces the old carbon transmitter, which needs line current and sounds muffled | $2–5 |
| Raspberry Pi Pico | Reads the hook switch and wipe button; plain Pico is fine | $4–6 |
| Momentary push button | Red, normally open. Mount it **recessed** so it can't be bumped | $3 |
| Small USB 2.0 hub | Powered from the NUC; fits inside the base | $8 |
| 2× 3.5 mm plugs, hookup wire, heat-shrink | | $5 |

## 1. Gut the base

Unplug the phone from any wall jack, permanently. Remove the ringer and the
network board (the block that the line cord and handset cord wire into). Nothing in the
phone needs line voltage anymore. Keep the cradle/hook-switch assembly and the
handset cord.

## 2. Microphone (handset mouthpiece)

1. Unscrew the mouthpiece cap and remove the carbon transmitter element.
2. Mount the electret capsule in the cup, facing the holes. A foam ring or hot glue
   holds it; keep glue off the capsule face.
3. Electret capsules are polarized: the terminal connected to the metal case is
   **ground (–)**.
4. Use the two handset-cord conductors that went to the old transmitter. At the
   base, solder them to a 3.5 mm plug: **+ to tip, – to sleeve**. Plug into the
   sound card's **mic** jack.

## 3. Earpiece

The original dynamic receiver element usually works driven straight from the
sound card's headphone output.

1. Find the two cord conductors that go to the receiver.
2. Solder them to a second 3.5 mm plug (tip and sleeve), and plug it into the
   **headphone** jack.
3. If it's quiet, raise `audio.output_gain` in `config/cellmate.toml`
   (1.5–2.5), or swap in a small 32 Ω earphone driver.

## 4. Hook switch → Pico

The cradle plunger moves a stack of leaf contacts. You need **one pair that
changes state when the handset lifts**.

1. Disconnect the phone from any telephone line and power. Use continuity mode
   to identify a pair of isolated switch contacts that changes state when the
   handset lifts. For a switch marked COM, NO, and NC, use COM and whichever
   contact closes when you lift the handset.
2. Wire one side to Pico **GP15 (physical pin 20)** and the other to **GND
   (physical pin 18)**. The Pico supplies the pull-up internally.
3. In the firmware, set `CONTACT_CLOSED_MEANS_OFF_HOOK = True` if lifting
   closes your pair, or `False` if it opens your pair.

## 5. Wipe button → Pico

Mount the button on the base (underside, or recessed in the side) and wire it
to **GP14** and **GND**. The software requires a **5-second hold**
(`hardware.wipe_hold_s`), then plays three falling tones and says "Everything
has been erased."

## 6. Flash the Pico

1. Hold BOOTSEL while connecting the Pico H with a data-capable micro-USB cable.
   Copy the stable [CircuitPython UF2 for the original Raspberry Pi Pico](https://circuitpython.org/board/raspberry_pi_pico/)
   to the `RPI-RP2` drive. The board restarts and mounts as `CIRCUITPY`.
2. Copy `firmware/pico_hook/code.py` to the root of `CIRCUITPY` as `code.py`.
3. On the NUC, run `ls -l /dev/serial/by-id/` and use the Pico's full symlink.
   Run `cat /dev/serial/by-id/<Pico-device>`, then lift and replace the handset.
   Confirm that lift produces `HOOK OFF` and replacement produces `HOOK ON`.
   Close the serial reader before starting Cellmate.
4. Set `hardware.input = "serial"` and point `hardware.serial_port` to that
   symlink in `config/cellmate.toml`.
5. Once audio and switch events are verified, enable both system services with
   `sudo systemctl enable --now cellmate-llm.service cellmate.service`. The
   phone waits for the model to be healthy and runs with the `audio` and
   `dialout` groups. Check startup with `journalctl -b -u cellmate.service`.
   After a reboot, verify that lifting and replacing the handset starts and ends
   a call before logging into the NUC.

### Copy the firmware and test the rotary dial from Linux

For a Pico already running CircuitPython, run these commands from the Cellmate
checkout. If the drive is visible but unmounted, run
`udisksctl mount -b /dev/disk/by-label/CIRCUITPY` first.

```bash
circpy=$(findmnt --noheadings --output TARGET --source LABEL=CIRCUITPY)
test -n "$circpy" && cp firmware/pico_hook/code.py "$circpy/code.py" && sync
```

For a fresh Pico H in BOOTSEL mode, download the UF2 linked above as
`~/Downloads/circuitpython-pico.uf2`, then run the following before copying
`code.py`.

```bash
boot_drive=$(findmnt --noheadings --output TARGET --source LABEL=RPI-RP2)
test -n "$boot_drive" && cp ~/Downloads/circuitpython-pico.uf2 "$boot_drive/" && sync
```

Stop Cellmate while testing so the monitor has the serial port to itself. Use the
Pico's path from `ls -l /dev/serial/by-id/` if it appears under a different
device name. The script requires `pyserial`, which is included in Cellmate's
`voice` dependencies.

```bash
sudo systemctl stop cellmate.service  # if running as a service
.venv/bin/python scripts/check_rotary_dial.py /dev/ttyACM0
```

The first hook line reports the current state. Lift and replace the handset to
see `HOOK OFF` and `HOOK ON`. Dial **1**, **5**, and **0** to see `DIAL:1`,
`DIAL:5`, and `DIAL:0`. To see the startup self-check, leave the monitor open
and repeat the `code.py` copy with the dial at rest. CircuitPython reloads the
file. Expect `GP20=1 GP21=0`. GP15 reads 0 with the handset lifted and 1 with it
down. Press Ctrl+C to close the monitor, then run
`sudo systemctl start cellmate.service` if you stopped the service.

For extra pulses, try raising `DIAL_DEBOUNCE_MS` from 8 to 10. For missed pulses,
try lowering it toward 5. If the fallback splits slow returns into multiple
digits, increase `DIAL_TIMEOUT_MS` from 300 so it exceeds the longest gap between
breaks. If a dial input fails to read high with its contact open, check the
shared ground and contact continuity. If the breakout LEDs are loading the
internal pull-ups, add a separate 10 kΩ resistor from each affected dial pin
(GP20 or GP21) to **3V3**. `DIAL_ONLY_OFF_HOOK = False` allows dialing with the
handset in either position.

### Party Line

With the NUC online, provision the Party Line Piper voices from the checkout.
The app loads and warms the enabled voices locally at startup.

```bash
./scripts/download_models.sh --party-line-only
```

To audition the directory and the character greetings through the handset,
stop the service, run the audition, and restart the service when done.

```bash
sudo systemctl stop cellmate.service
.venv/bin/python scripts/audition_voices.py --party-line
sudo systemctl start cellmate.service
```

Enable or disable the feature with `[party_line].enabled` in the service config
and restart. With the feature enabled, lift the handset and wait four seconds
to reach Cellmate, or dial 0 for Dorothy's directory. Dial 1–6 to choose a
person, 7 or 8 for the out-of-service recording, or 9 twice to hear two
different mystery callers. Try dialing a new number during a reply and hanging
up during ringback. The old audio should stop on either action. Check
`journalctl -fu cellmate.service` for `dial to greeting ms` and the turn timing
with `first_reply=1` and the extension number.

Edit `config/party_line.toml` and add a persona prompt to add a character on a
free extension. Provision its voice with the same command above. The operator
directory reflects enabled entries. A character's name determines its memory
ID, so keep the name stable to retain its summaries. The red wipe button
clears every extension's summaries and the shared preferred name.

## 7. Audio check

```bash
arecord -l && aplay -l                      # find the USB card
.venv/bin/cellmate doctor -v                # lists PortAudio devices
```

Set `audio.input_device` and `audio.output_device` to a substring of the USB
card's name (e.g. `"USB Audio"`) that matches exactly one device, or to its ALSA
card id as `"hw:CARD=<id>"` (the name in `cat /proc/asound/cards`; it survives
re-plugging, unlike card numbers). `cellmate doctor` lists input and output
devices separately and shows which one each setting resolves to. A device
that isn't found is an error at startup: Cellmate never falls back to the
NUC's speakers or HDMI. Output runs at `audio.output_sample_rate` (48 kHz);
the voice is resampled to it once, in Cellmate.

**Handset in the NUC's front headset jack instead of a USB card.** A 4-pole
(CTIA) handset works in the front jack: the ALC233 detects the mic and routes
capture to it, no mixer source switch needed. On a desktop install, though,
PulseAudio owns the card and the system service can't open it. Run
`scripts/use_hw_audio.sh` once (sudo): it turns PulseAudio off for all users,
points ALSA's `default` device at the onboard card with rate conversion (the
codec only runs at 44.1/48 kHz stereo), sets full output, full capture and mic
boost, and saves the mixer. Then use `input_device = "default"` and
`output_device = "default"`. Its header says how to undo it.

Speak into the handset and tune
`audio.vad_threshold_db` if it misses quiet speech (lower it, e.g. -48) or
triggers on hiss (raise it, e.g. -36). If people get cut off mid-thought,
raise `audio.silence_to_end_s` to about 1.5.

## 8. Make the NUC private

Cellmate never writes transcripts to disk, but the OS can still leak things.
`cellmate doctor` checks the first two.

* **Swap**: RAM can be paged to disk. Use zram (`sudo apt install
  systemd-zram-generator`) or turn swap off (`sudo swapoff -a` and remove it from
  `/etc/fstab`).
* **Transcript logging** stays off (`log_transcripts = false`). Logs record
  only that a safety event happened and its category, never the words.
* **Full-disk encryption**: choose LUKS during Ubuntu install. A headless phone
  can't type a passphrase at boot, so either use TPM auto-unlock (protects a
  removed drive, not a stolen whole device) or accept typing it once per boot
  with a keyboard. Memory is encrypted separately either way, and the wipe
  button crypto-shreds its key.
* **Truly offline**: after installing, disable Wi-Fi and Bluetooth in the BIOS
  and leave Ethernet unplugged. `llama-server` binds only to 127.0.0.1
  regardless. Updates then mean plugging in Ethernet on purpose.
* Optional: `Storage=volatile` in `/etc/systemd/journald.conf` so logs vanish
  at reboot.

## What to expect

On a recent Core i5/i7 NUC, plan on roughly 1–3 seconds from when you stop
talking to the first spoken word: about 1 s for Whisper, then a sentence's
worth of model tokens, then Piper. These are rough estimates, so measure
yours. If it feels slow, try `stt.model = "base.en"` first, then a smaller
LLM.

## Later

* **Rotary dial as a menu**: dial 1 for a breathing exercise, 0 for crisis
  numbers read aloud, 9 to hear what Cellmate remembers. The Pico can count
  dial pulses on a spare pin.
* **A gentle ring**: a small speaker in the base for an opt-in daily check-in.
  The original bell needs ~90 V AC, so skip it.
* **Barge-in**: let the person interrupt while Cellmate is talking. This needs
  echo cancellation, which is why the NUC build is half-duplex.
