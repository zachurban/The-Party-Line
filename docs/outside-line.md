# Outside Line

Extension 8 uses the NUC as a Bluetooth Hands-Free unit and the paired cell phone
as the cellular Audio Gateway. Dorothy uses the existing Party Line Piper voice.
Cellmate opens the two audio routes only for a call it places or answers. It
keeps the number in RAM for dialing and excludes outside-line calls from its
speech recognition, LLM, transcript and memory. Your phone and carrier may keep
their normal call history.

## Install and check the audio stack

Run these checks on the NUC as the Cellmate service user.

```sh
cat /etc/os-release
pipewire --version
wireplumber --version
bluetoothctl --version
systemctl --user status pipewire wireplumber
systemctl --user cat wireplumber
systemctl cat bluetooth ofono
```

On Debian-based systems, install `bluez`, `ofono`, `rfkill`, `pipewire`,
`pipewire-bin`, `libspa-0.2-bluetooth`, and `wireplumber` from a compatible
package source. Install the optional Python dependency into Cellmate's existing
environment from the checkout with `.venv/bin/pip install '.[outside-line]'`.

The development host reported Ubuntu 22.04, PipeWire 0.3.48 and BlueZ 5.64,
with no WirePlumber or oFono installed. Deploy a matched stack with
WirePlumber 0.5 or newer and its required PipeWire version. WirePlumber 0.5
requires at least PipeWire 1.0.2. Cellmate relies on WirePlumber's
`node.dont-fallback` and `node.dont-move` to keep call audio on the
explicitly selected endpoints. Replace an older stack before enabling the
feature. Use a single session manager and a single Bluetooth audio backend.
[WirePlumber releases](https://pipewire.pages.freedesktop.org/wireplumber/resources/releases.html)

## Configure HFP only

Use the configuration directory for the account running WirePlumber. For a
standard WirePlumber 0.5 user service, create
`${XDG_CONFIG_HOME:-$HOME/.config}/wireplumber/wireplumber.conf.d/90-outside-line.conf`.
If the service overrides the configuration search path, use that path.
For a dedicated headless account, the profile setting below allows Bluetooth
monitoring without an active graphical session. Keep one WirePlumber instance
responsible for the adapter. [WirePlumber configuration](https://pipewire.pages.freedesktop.org/wireplumber/daemon/configuration/conf_file.html)
[Bluetooth configuration](https://pipewire.pages.freedesktop.org/wireplumber/daemon/configuration/bluetooth.html)

```ini
monitor.bluez.properties = {
  bluez5.hfphsp-backend = "ofono"
  bluez5.roles = [ hfp_hf ]
}
wireplumber.profiles = {
  main = {
    monitor.bluez.seat-monitoring = disabled
    monitor.bluez-midi = disabled
  }
}
wireplumber.settings = {
  bluetooth.autoswitch-to-headset-profile = false
}
monitor.bluez.rules = [
  {
    matches = [ { factory.name = "api.bluez5.sco.source" } ]
    actions = { update-props = { node.autoconnect = false media.class = "Audio/Source" api.bluez5.internal = false } }
  }
  {
    matches = [ { factory.name = "api.bluez5.sco.sink" } ]
    actions = { update-props = { node.autoconnect = false media.class = "Audio/Sink" } }
  }
]
```

Use the packaged oFono service with Bluetooth HFP HF support. In
`sudo systemctl edit ofono`, copy the installed `ExecStart` from
`systemctl cat ofono`, clear the original with an empty `ExecStart=` line,
and add `--plugin=bluez5,hfp_bluez5,hfpmodem` to the replacement command.
Preserve the packaged executable path and other service flags. Use the
matching plugin names from your oFono build if the distribution renamed
them. This loads Bluetooth discovery, the HF profile and its modem driver.
Keep oFono AT debugging, Bluetooth debug and packet logging off.
[oFono HF plugin](https://github.com/rilmodem/ofono/blob/master/plugins/hfp_hf_bluez5.c)
[oFono AG plugin](https://github.com/rilmodem/ofono/blob/master/plugins/hfp_ag_bluez5.c)

Use the same systemd override pattern for `bluetooth.service`, adding
`--noplugin=network,sap,input,hog,health` to the installed `bluetoothd` command.
If there is already a plugin denylist, merge these names into it. Leave
`obexd` stopped and disabled or masked for the audio account if installed
(`systemctl --user mask --now obex.service`). Disable any desktop phone
integration or Bluetooth sharing service. On the phone, leave calls enabled for
the NUC and turn off contact sharing, message access, media audio and internet
sharing wherever the phone exposes those controls.

Restart the daemons and check that the service account can use oFono and
PipeWire. Start WirePlumber under the account that owns the handset's PipeWire
graph. If Cellmate runs as a system service with `User=`, point it at that
account's PipeWire session by setting `Environment=XDG_RUNTIME_DIR=/run/user/UID`
in a service drop-in, with the numeric UID from `id -u`. For a headless
deployment where the user service must start at boot, enable linger for the
dedicated audio account using `sudo loginctl enable-linger USER`. The existing
Cellmate IP sandbox can stay enabled.

```sh
sudo systemctl restart bluetooth ofono
systemctl --user restart pipewire wireplumber
busctl --system call org.ofono / org.ofono.Manager GetModems
wpctl status
```

If system D-Bus rejects access, inspect the installed oFono D-Bus policy
(`dpkg -L ofono` lists the package paths on Debian-based systems). Grant only
the Cellmate account access to the required oFono service and keep the
distribution's policy for other users. PipeWire also needs access to
`org.ofono.HandsfreeAudioManager` to register its audio agent.

## Pair manually once

Unblock Bluetooth with `sudo rfkill unblock bluetooth`, open Bluetooth settings
on the cell phone, and run `bluetoothctl`. Substitute the phone MAC address.

```text
power on
pairable on
agent DisplayYesNo
default-agent
scan on
pair AA:BB:CC:DD:EE:FF
scan off
trust AA:BB:CC:DD:EE:FF
connect AA:BB:CC:DD:EE:FF
info AA:BB:CC:DD:EE:FF
discoverable off
pairable off
agent off
quit
```

Confirm the displayed passkey on both devices during pairing. Decline prompts
for contacts or messages. Trust applies to this manually verified phone and
allows reconnection. Cellmate never pairs a device. Keep only one connected
HFP phone. Confirm that `GetModems` reports `Type=hfp`, `Powered=true` and
`org.ofono.VoiceCallManager`. If pairing worked but HFP did not connect, use
`bluetoothctl connect PHONE_MAC` again once oFono and WirePlumber are running.

## Enable extension 8

Use `wpctl status` and `wpctl inspect ID` as the service account to find the
two `node.name` values for the USB-C handset. Find the microphone source and
the earpiece sink on the same USB device. Keep Cellmate's existing audio
device settings explicitly pointed at that handset for Party Line. The examples
below are placeholders. Use the config file in the service's `ExecStart` and
keep `[party_line]` enabled and the existing Piper setup.

```toml
# Top-level key, before the first TOML table.
OUTSIDE_LINE_ENABLED = true

[outside_line]
handset_source = "alsa_input.usb-YOUR_HANDSET.mono-fallback"
handset_sink = "alsa_output.usb-YOUR_HANDSET.analog-stereo"
```

Restart Cellmate. While it handles a call, `wpctl status` should show the
temporary `cellmate-outside` streams targeting the handset and phone SCO
nodes. If the phone answers but the call falls back to Dorothy, check for
both SCO nodes and confirm the handset has a duplex profile and PipeWire can
open it. A carrier announcement or voicemail that actually answers is played
through the handset as ordinary call audio.

## Return to air-gapped operation

Set `OUTSIDE_LINE_ENABLED = false`, restart Cellmate, and run
`sudo rfkill block bluetooth`. Check `rfkill list bluetooth` for a soft or
hard block and keep the existing Wi-Fi and Ethernet isolation in place.
The flag disables the Cellmate integration. The rfkill block disables the
Bluetooth radio.

## Manual test checklist

- Dial 8, hear Dorothy and the dial tone, then dial a known test number.
  Verify the tone stops at the first digit, the call starts after four seconds
  of silence, and speech is audible both ways.
- Replace the handset during a live call. The cell phone ends the call and the
  temporary audio routes disappear. Dial a Party Line extension afterward.
- Dial an invalid test number or a busy test line. If the network rejects the
  call before it connects, hear Dorothy's unavailable prompt and the Party Line
  dial tone.
- Move the cell phone out of range, then dial 8. Verify Dorothy's unavailable
  prompt. Repeat with Bluetooth blocked using rfkill.
- Call the cell phone with the handset down. Verify the ring-start message
  in the Cellmate journal. Lift the handset, verify ring-stop and two-way audio.
- Hang up from the calling phone before lifting the handset. Verify ring-stop.
  Also call while a Party Line character is speaking and verify Cellmate leaves
  the incoming call to the cell phone.
- Set the flag to false and restart. Dial 8 and hear Dorothy's unavailable
  prompt. Verify extension 0 and another Party Line extension still work.
- During a test outside call, verify the journal contains no digits or caller
  information, no AI turn occurs and the call does not appear in Cellmate memory.
