# The Party Line

A vintage rotary phone that calls Bellweather, a small 1950s American town that
doesn't exist.

Dial 2 and Mabel picks up at the diner. Dial 4 for Frank at the tavern, or 0 for
Dorothy, who runs the switchboard and swears she never listens in. The residents
are AI characters with their own voices and opinions. They remember your calls,
and they gossip about each other between them.

A Raspberry Pi Zero 2 W hidden in
the base reads the original hook switch and rotary dial, plays the dial tone,
and puts your call through.
A battery under the dial powers it, so everything fits inside the phone and it
can go anywhere there's Wi-Fi or a phone hotspot.

<p align="center">
  <img src="docs/images/cellmate-phone.jpg" width="48%" alt="Black rotary desk telephone with its handset on the cradle, seen from above on a wooden desk">
  <img src="docs/images/cellmate-pi-zero-inside.jpg" width="48%" alt="The same telephone with its cover off: a Raspberry Pi Zero 2 W on an orange 3D-printed sled, wired to the hook switch and rotary dial">
</p>
<p align="center"><em>Left: the finished phone. Right: the Pi Zero 2 W on its 3D-printed sled, behind the original dial, photographed on wall power before the battery went in.</em></p>

> **This build is online.** During a call, your voice goes to the OpenAI Realtime
> API over Wi-Fi. For a version that never touches the network, see the
> [Intel NUC backup design](#backup-design-intel-nuc-fully-offline).

> The characters are AI, for entertainment and company. This is **not therapy** and
> not a medical device. See [Disclaimer](#disclaimer).

**Why does the code say "Cellmate"?** That was the project's first name, and it's
still the name of the character on line 1 and of the commands, such as
`cellmate-pi`.

## How it works

```
 hook switch ──┐
               ├─ GPIO ─► Raspberry Pi Zero 2 W ◄── Wi-Fi ──► OpenAI Realtime API
 rotary dial ──┘            │        ▲                        (hears and speaks)
                            ▼        │
                     USB handset (earpiece and mic)

              on the Pi: dial tone, ringback, Dorothy's directory,
                         encrypted notes and gossip (var/)
```

* **The Pi is the switchboard.** It decodes the dial, makes the telephone
  sounds, and opens a new Realtime session for each call.
* **A real conversation.** You can interrupt, and it stops to listen.
* **Memory stays on the Pi.** After a call it keeps a short encrypted note, not a
  recording or transcript. When you call again, the relevant notes are sent to
  OpenAI with the character's instructions.

## What you need

| Part | Notes |
|---|---|
| Rotary desk phone | A Western Electric 500 here. eBay is a good place to find one: search for "Western Electric 500 rotary phone". It doesn't need to work as a telephone, but the dial should turn and return smoothly and the hook should spring back. Keep the shell, dial and hook mechanism |
| Raspberry Pi Zero 2 W | With pre-soldered headers |
| microSD card | Raspberry Pi OS Lite, 64-bit |
| USB handset | Native Union POP Phone; provides the earpiece and mic |
| Micro-USB OTG adapter | Connects the handset to the Pi's USB port |
| Micro limit switch | Sits under the hook mechanism |
| WAGO lever connectors (6), two-slot | Join the phone's dial and hook switch wires to the jumper wires, with no soldering |
| Female jumper wires | Run from the WAGO connectors to the Pi's GPIO header |
| 3D-printed sled | Holds the Pi and connectors on the phone's base plate. [Files and print settings](hardware/sled/README.md) |
| PiSugar 3 Air | Charging and power board that mounts under the Pi. The battery isn't included. It uses GPIO 2 and 3, so leave those free |
| 3.7 V LiPo battery | One cell with a JST-PH 2.0 mm plug. This phone uses a 2,500 mAh Adafruit #328. **Read the [polarity warning](hardware/sled/README.md#battery) first** |
| M2.5 standoffs, 8 mm (4) | Small threaded posts, one per corner, that hold the Pi and PiSugar up off the sled |
| OpenAI API key | Calls are billed to your OpenAI account |

## Wiring

Each contact connects a GPIO pin to ground. The Pi's internal pull-ups do the
rest, so there's no Pico and there are no resistors.

| Contact | GPIO | Physical pin | Ground pin |
|---|---|---|---|
| Hook switch | 17 | 11 | 9 |
| Dial pulse (blue; green to ground) | 27 | 13 | 14 |
| Dial off-normal (white; other white to ground) | 22 | 15 | 25, or any free ground pin |
| Wipe button (optional) | 23 | 16 | 20 |

The joints are made with six WAGO lever connectors, which sit in the 3D-printed sled:

1. Cut one end off a female jumper wire and strip it. Strip the matching dial or
   hook switch wire too, to the length marked on the connector.
2. Lift a lever, push one bare wire all the way in, and close it. Do the same for
   the other wire in the next slot. Every wire in a connector is joined together.
3. Tug each wire gently to check that it holds, then push the jumper's plug onto
   the GPIO pin in the table.

Each of the six wires gets its own connector and jumper: two from the hook switch
and four from the dial. Make these connections with the power off.

![Side view with the cover off: a flat silver battery on the base plate under the tilted dial, and the Pi stacked on the PiSugar board at the back of the orange sled](docs/images/battery-under-dial.jpg)

The PiSugar 3 Air sits under the Pi, and its battery goes on the base plate under
the dial. [How to fit them](hardware/sled/README.md#battery). The
phone's software doesn't read its battery level or control its power yet.

## Install

### 1. Wi-Fi name and password

Enter these in [Raspberry Pi Imager](https://www.raspberrypi.com/software/) when
you flash the microSD card. In its settings, before writing the card:

* set a username and password for the Pi, and turn on SSH;
* enter your **Wi-Fi name and password**, exactly as they appear on your router or
  phone hotspot, and your country.

The Pi joins that network by itself when it boots. The Pi Zero 2 W only sees
**2.4 GHz** Wi-Fi, so set a phone hotspot to 2.4 GHz (or its compatibility mode).

To add another network later, connect to the Pi over SSH and run `sudo nmtui`.
Choose **Edit a connection → Add → Wi-Fi**, then type the name (SSID) and
password. This works even if that network isn't in range yet. The Pi remembers
every network you add.

**Taking the phone with you?** Add your cell phone's hotspot before you leave
home. Then turn the hotspot on wherever you are and the phone has a connection.

> Wi-Fi passwords are stored by Raspberry Pi OS on the microSD card, never in
> this repository. Don't put them in `config/pi.toml` or any other project file.

### 2. The phone software

Connect to the Pi over SSH, then:

```sh
git clone https://github.com/zachurban/The-Party-Line.git cellmate
cd cellmate
./scripts/pi_install.sh              # packages, Python environment, API key, services

.venv/bin/cellmate-pi audio          # test the earpiece and mic
.venv/bin/cellmate-pi gpio           # lift the handset and dial a few digits

sudo systemctl enable --now cellmate-pi                  # start now and on every boot
sudo systemctl enable --now cellmate-chisme.timer        # optional: daily Party Line gossip
```

[docs/PI.md](docs/PI.md) is the full guide, with troubleshooting and tuning.

## Using the phone

After power-up the phone is silent. Press the hook switch once and **Cellmate
calls you**: the earpiece rings, and lifting the handset answers. Dial during the
call to switch lines, and hang up to end it. For an ordinary phone that gives a
dial tone when you lift it, set `wake_call = false` in `config/pi.toml`.

| Dial | Who answers |
|---|---|
| 1 | Cellmate, the fellow who lives in the telephone |
| 2 | Mabel, diner waitress |
| 3 | Sergeant Briggs |
| 4 | Frank, bartender |
| 5 | Artie, late-night radio host |
| 6 | Reginald, butler |
| 7 | The Time Line: dial a year next and talk to someone living in it ([1945 so far](docs/PI.md#8-the-time-line-dial-a-year)) |
| 8 | Crossed Wires: two characters already mid-argument |
| 9 | A mystery caller |
| 0 | Dorothy, the operator, reads the directory |

Things you can say during a call:

* **"Volume up"** or **"volume down"** adjusts the earpiece.
* **"Forget this call"** skips that call's note and gossip.
* **"Erase all memory"**, then the code word **"taco"**, wipes everything saved on the phone.

An optional running joke has the characters gossip about whoever built them. It's
off by default. To use it, put your own name in `config/creator.toml` and set
`creator = true` in `config/pi.toml`.

The characters also gossip about each other between calls. That's the
[Chisme Engine](docs/PI.md#7-party-line-gossip-the-chisme-engine).

## Privacy and safety

* **What leaves the phone:** call audio, the character's instructions, and saved
  notes and gossip used for context. After a call, text from it may also be sent
  to write the gossip. Erasing the phone's memory can't retract what was already
  sent.
* **What stays:** notes and gossip, encrypted in `var/`. Transcripts are never
  saved or logged.
* **To keep less:** `send_prior = false` stops sending earlier notes and gossip.
  `mode = "off"` under `[memory]` means nothing survives hang-up.
* **In a crisis:** every character is instructed to drop the act and suggest 988
  or emergency services. On this build that depends on the AI model following its
  instructions; the NUC build's scripted safety screen doesn't run on live calls
  here. **The phone cannot call 911 or 988.**

## Backup design: Intel NUC, fully offline

The original build runs everything on a small PC beside the phone: Whisper for
speech recognition, a local language model, and Piper for the voice. A Raspberry
Pi Pico reads the hook switch and dial. It needs no cloud, account or network
connection, but the phone has to stay plugged into the PC.

It shares this repository's prompts, characters and memory format:

* [docs/NUC.md](docs/NUC.md): setup, commands, models, voices and Outside Line
* [docs/HARDWARE.md](docs/HARDWARE.md): wiring the phone to the NUC
* [docs/DESIGN.md](docs/DESIGN.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md)

## Layout

```
cellmate_pi/       the Pi Zero app: GPIO, dial, audio, Realtime calls, gossip
cellmate/          the NUC app; its memory and safety modules are shared with the Pi
config/            pi.toml (Pi), cellmate.toml (NUC), party_line.toml and creator.toml
assets/            system prompt, Party Line characters, year packs, operator recordings
scripts/           pi_install.sh (Pi), install.sh (NUC), tests and benchmarks
systemd/           service units for both builds
hardware/          3D-printed sled: STL, OpenSCAD and fit template
firmware/          Pico hook controller (NUC only)
data/              jokes and the safety evaluation prompts
docs/              guides for both builds, and images
tests/             unit and end-to-end tests
```

To run the tests on any computer:

```sh
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,pi]" pyserial
.venv/bin/pytest
```

## Disclaimer

The Party Line is not a substitute for professional therapy, psychiatric care, or
crisis services, and is not a medical device. It is not intended to diagnose,
treat, cure, or prevent any condition. It is provided for educational,
experimental, and personal-development purposes only. It cannot place calls;
in an emergency, use a phone to call 911, or call or text 988 (US).

Several US states regulate AI that offers therapy or mental-health services
(for example Illinois and Nevada restrict it, and Utah requires disclosures).
If you distribute or sell this project, get legal advice and don't market it as
therapy.

## License

Apache 2.0. The NUC build's speech dependencies are installed separately, under their own
licenses:

| Component | License |
|---|---|
| Kokoro-82M model weights | Apache-2.0 |
| `kokoro-onnx` | MIT |
| `espeakng-loader` (bundles espeak-ng) | MIT; espeak-ng itself is GPL-3.0 |
| `phonemizer` | GPL-3.0-or-later |
| ONNX Runtime | MIT |
| Piper (`piper-tts`) | GPL-3.0-or-later |

If you distribute this project bundled with these, review the GPL terms for the
combined work.
