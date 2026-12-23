# The Party Line on a Raspberry Pi Zero 2 W

In this build a Pi Zero 2 W sits inside the phone. It reads the hook switch and
rotary dial on its own GPIO pins (no Pico), plays the dial tone and ringback,
and carries each call to the OpenAI Realtime API over Wi-Fi. The code is in
`cellmate_pi/` and the settings are in `config/pi.toml`. The prompts, Party Line
characters and encrypted caller memory are the same files the NUC build uses.

Unlike the NUC build, this one is **online**. Call audio goes to OpenAI. Memory
notes stay on the Pi in `var/`, encrypted as before.

## 1. Wiring

Every contact goes between a GPIO pin and ground, and the code turns on the Pi's
internal pull-ups. GPIO 2 and 3 (pins 3 and 5) stay free for the PiSugar 3 Air
that powers the Pi.

| Contact | GPIO | Physical pin | Ground |
|---|---|---|---|
| Hook switch (red micro limit switch, COM + the contact that closes on lift) | 17 | 11 | 9 |
| Dial pulse (blue; green to ground) | 27 | 13 | 14 |
| Dial off-normal (white; other white to ground) | 22 | 15 | 25, or any free ground |
| Wipe button (optional) | 23 | 16 | 20 |

- If lifting the handset **opens** your hook contact instead, set
  `hook_closed_means_off_hook = false`.
- For a wipe button, set `wipe_pin = 23`. Without one, memory can still be
  erased by voice (section 5).

## 2. Install

On the Pi (Raspberry Pi OS Lite, 64-bit, with SSH and Wi-Fi set in Imager; see
[Wi-Fi name and password](../README.md#1-wi-fi-name-and-password)):

```sh
git clone https://github.com/zachurban/The-Party-Line.git cellmate
cd cellmate
./scripts/pi_install.sh
```

The script installs packages, creates `.venv`, asks for your OpenAI API key,
which it saves root-only in `/etc/cellmate/openai.env`, and installs the
`cellmate-pi` service without starting it. Set the Pi's time zone
(`sudo raspi-config` → Localisation) so Cellmate knows the time of day.

## 3. Check each piece

```sh
.venv/bin/cellmate-pi audio     # dial tone in the earpiece, then 4 s recorded and played back
.venv/bin/cellmate-pi gpio      # prints HOOK OFF / HOOK ON / DIAL START / DIAL 5 ...
```

- If `audio` can't find the handset, change `[audio] device` to part of the
  name it lists.
- If `gpio` shows wrong digits, check the dial wiring first. Then try
  `dial_debounce_ms` between 5 and 15.

A full call without the hook switch, typing `u` (pick up), `4` (dial) and `h` (hang up):

```sh
set -a; . <(sudo cat /etc/cellmate/openai.env); set +a
.venv/bin/cellmate-pi run --console
```

## 4. Run it on boot

```sh
sudo systemctl enable --now cellmate-pi
journalctl -u cellmate-pi -f
```

## 5. Using the phone

- **After power-up** (with `wake_call = true`): the phone stays silent until you press
  the hook switch once (lift the handset and press the switch, or set the handset back
  down). Then Cellmate calls you: the earpiece rings, and lifting the handset (letting
  the switch up) answers with Cellmate on the line. Dial during the call to switch
  lines. Press the switch to end the call: the phone goes quiet again (letting the
  switch up starts nothing) until the next press, when Cellmate calls again. It also
  goes quiet if nobody answers within `wake_ring_s`. With `wake_call = false` it's an
  ordinary phone: lift for dial tone.
- **Lift the handset:** dial tone. Dial within 4 seconds, or Cellmate answers.
- **1** Cellmate · **2-6** Party Line · **9** mystery caller · **0** Dorothy reads the directory.
- **Dial during a call** to switch lines: the call ends (its note is saved as on
  hang-up) and the new number rings. Dialing the number you're already on, or one
  that isn't in service, is ignored so a slip doesn't drop the call.
- **8 Crossed Wires** (with `[chisme] enabled`): you're on a crossed line, overhearing two
  characters already mid-argument about the latest gossip. Stay quiet and they keep at it
  (up to `crossed_wires_turns` more rounds); speak, cough or interrupt and they gasp and
  pull you into the drama. Dorothy doesn't list it in the directory. (The NUC's outside
  line, also on 8, needs Bluetooth and isn't in this build.)
- **7 the Time Line** (with `time_line = true`): Dorothy asks for a year; dial its four digits.
  See [section 8](#8-the-time-line-dial-a-year).
- **Numbers not in service:** the three not-in-service tones, then dial tone again.
- **"Volume up" / "volume down"** (or "louder" / "softer") on its own during any call steps the
  earpiece about 3 dB and beeps at the new level; two low blips mean it's at the limit. The level is
  remembered across calls and reboots (`var/volume.json`). Settings: `volume_*` under `[audio]`.
- **"Erase all memory"**, then the code word ("taco"), wipes memory, Party Line gossip included.
  **"Forget this call"** skips that call's note and its rumor.
- **Silence for 2 minutes, or 30 minutes in total:** the far end hangs up and you hear
  fast busy. The same happens if the Wi-Fi or the API is down.

## 6. Tuning (`config/pi.toml`)

| Symptom | Setting |
|---|---|
| The voice cuts itself off (earpiece leaking into the mic) | `half_duplex = true` (you can't interrupt it then) |
| It answers before you've finished | `eagerness = "low"` |
| Too slow or too costly | `model = "gpt-realtime-2.1-mini"` |
| Earpiece too quiet | `output_gain = 1.5` |
| Different voices | `[voices]` table |

## 7. Party Line gossip (the Chisme Engine)

With `[chisme] enabled = true` the characters gossip, 1960s telenovela style
(`cellmate_pi/chisme_engine.py`):

- **After each call** (in the background, so hanging up never waits), `gpt-4o-mini`
  twists one mundane detail into a rumor, sometimes dragging in another character.
  If an earlier rumor came up, it mutates into a juicier version (the Telephone Game).
  Nothing about health, money, romance, crime or anyone's private details.
- **When you dial someone**, they get the newest one or two rumors they haven't heard,
  and pass them on in their own style. Dorothy swears she never listens in, then lets
  something slip after reading the directory.
- **Every morning at 7:00** `cellmate-chisme.timer` adds one off-screen development (a
  feud, an alliance, a petty scandal), so the Party Line moves on even if nobody calls:

  ```sh
  sudo systemctl enable --now cellmate-chisme.timer
  systemctl list-timers cellmate-chisme.timer        # next run
  sudo systemctl start cellmate-chisme.service       # one development now
  journalctl -u cellmate-chisme -n 5
  ```

- **Try it without the phone:** `.venv/bin/python scripts/test_chisme.py` (offline, canned
  replies) or `... --live` (real `gpt-4o-mini`; needs `OPENAI_API_KEY`). Both use a
  throwaway database.

The gossip is stored in `var/chisme.db`, with the text encrypted by `var/chisme.key`.
The words of a call stay in memory only until its rumor is written. They're never saved
or logged. Set `memory.mode = "off"` or `[chisme] enabled = false` to turn gossip off.

## 8. The Time Line (dial a year)

Dial **7**, then a year: 1-9-4-5. Dorothy puts you through, an old broadcast plays, and someone
living in that year turns down the radio and answers. They know nothing later than their own
date. While you're connected:

- **0** gets Dorothy, who says the person was invented and what really happened next.
- **7** asks for another year. Any other number switches lines as usual.

Years without a pack get the nearest one, and Dorothy says so. So far there's one pack, **1945**:
Baltimore, the evening Japan's surrender was announced. Two people take turns answering, a
shipyard welder and a Pullman porter, because the same night looked different to each.

These calls leave no notes and no gossip, and the characters see nothing from earlier calls.
The audio still goes to OpenAI like any other call.

### The broadcast

The recording isn't in this repository, because most US recordings from 1923 on are still
under copyright. Each pack names one on the Internet Archive, and this copies a short clip
to the phone:

```sh
sudo apt-get install -y ffmpeg
.venv/bin/python scripts/fetch_broadcasts.py 1945
aplay var/timeline/1945.wav                                    # listen before students do
.venv/bin/python scripts/fetch_broadcasts.py 1945 --start 95   # try another spot
```

Without a clip you hear tuning static, then the greeting.

### Adding a year

Copy `assets/timeline/1945.toml` to `<year>.toml` and change everything in it: the date and place,
the facts, the people, the broadcast. Restart the service. The rules every character follows are
in `assets/timeline/shared.md`.

- **Check every fact** and list where it came from under `sources`. The character leans on them.
- **Invent the people.** Don't put words in a real person's mouth.
- **Dorothy's lines** (`connect_line`, `after_line`) are recordings. Render them on another computer
  with `scripts/render_operator.py /path/to/kokoro year_1969 after_1969`. A missing one is skipped.
- **For a class,** have the teacher read the pack and try a call first. The facts are fixed, but
  the conversation is improvised by an AI and can still get things wrong.

## 9. Optional extras

All of these are off by default and are set in `config/pi.toml`. They have had
less use than the rest, so try them at the bench first.

| Extra | Setting |
|---|---|
| Quiet background sounds for each character's room | `ambience = 0.008` under `[audio]` |
| Two characters on one call, dial 7 | `living_seven = true` and `time_line = false` under `[party_line]` |
| "Call me back" and scheduled rings (earpiece only) | `enabled = true` under `[callbacks]` |
| Characters joke about the phone's builder | `creator = true` under `[party_line]`, after putting your name in `config/creator.toml` |
| Low-battery warning | `battery_path`, if your battery appears in `/sys/class/power_supply` |
| Delete old call notes automatically | `retention_days` under `[memory]` |
| Performance numbers in the log | `diagnostics_s = 60` |
