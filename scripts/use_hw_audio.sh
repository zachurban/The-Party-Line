#!/usr/bin/env bash
# Give Cellmate the onboard sound card directly (headless appliance).
#
# On a desktop install, PulseAudio holds the card for the logged-in user (and
# for the login screen), so Cellmate's system service can't open it. This:
#   1. masks PulseAudio for every user, including the login screen, and stops
#      it from auto-starting; desktop sound settings will show no devices;
#   2. makes ALSA's "default" device a plug onto the onboard card, so Cellmate
#      can record at 16 kHz mono and play at the voice's rate (the codec itself
#      only runs at 44.1/48 kHz stereo);
#   3. sets the mixer for a handset in the front headset jack (mic boost +20 dB) and saves it, so
#      it is restored on every boot.
#
# Undo:
#   sudo systemctl --global unmask pulseaudio.service pulseaudio.socket
#   sudo rm /etc/pulse/client.conf.d/00-cellmate-no-autospawn.conf /etc/asound.conf
#   (and if it exists: sudo mv /etc/asound.conf.before-cellmate /etc/asound.conf)
#   systemctl --user start pulseaudio.socket      # or log out and back in
#
# usage: scripts/use_hw_audio.sh [card-name]      (default: PCH, the onboard HDA card)
set -euo pipefail
CARD="${1:-PCH}"

[ -e "/proc/asound/$CARD" ] || { echo "No ALSA card named $CARD (see: cat /proc/asound/cards)"; exit 1; }

echo "==> PulseAudio off for all users (sudo)"
sudo systemctl --global mask pulseaudio.service pulseaudio.socket
sudo mkdir -p /etc/pulse/client.conf.d
echo "autospawn = no" | sudo tee /etc/pulse/client.conf.d/00-cellmate-no-autospawn.conf >/dev/null
systemctl --user stop pulseaudio.socket pulseaudio.service 2>/dev/null || true

echo "==> ALSA default device -> card $CARD (with rate/channel conversion)"
if [ -e /etc/asound.conf ] && ! grep -q 'cellmate' /etc/asound.conf; then
  sudo cp /etc/asound.conf "/etc/asound.conf.before-cellmate"
  echo "   (saved the old /etc/asound.conf as /etc/asound.conf.before-cellmate)"
fi
sudo tee /etc/asound.conf >/dev/null <<EOF
# Written by Cellmate scripts/use_hw_audio.sh: the phone owns the onboard card.
pcm.!default {
  type asym
  playback.pcm { type plug; slave.pcm "hw:$CARD,0" }
  capture.pcm  { type plug; slave.pcm "hw:$CARD,0" }
}
ctl.!default { type hw; card $CARD }
EOF
if [ -f "$HOME/.asoundrc" ]; then
  echo "   note: $HOME/.asoundrc exists and overrides /etc/asound.conf for $USER; check it points at the same card"
fi

echo "==> Mixer: full output, no mic in the earpiece, full capture, mic boost +20 dB"
amixer -q -c "$CARD" sset Master 100% unmute
amixer -q -c "$CARD" sset Mic 0% mute 2>/dev/null || true   # mic -> earpiece loopback (sidetone) off
amixer -q -c "$CARD" sset Capture 100% cap
# Not 100%: at +30 dB boost (+60 dB with Capture) the electret's bias drove the ADC into the rail
# (80% of samples clipped, DC -0.4) on the Opis handset; +20 dB is clean with a -52 dBFS idle floor.
amixer -q -c "$CARD" sset 'Mic Boost' 2 2>/dev/null || true
sudo alsactl store "$CARD"

echo "==> Check"
if fuser /dev/snd/* 2>/dev/null | grep -q .; then
  echo "   something still holds the card:"; fuser -v /dev/snd/* 2>&1 | tail -n +2
else
  echo "   card is free"
fi
echo "Done. Cellmate's config should use input_device = \"default\" and output_device = \"default\"."
