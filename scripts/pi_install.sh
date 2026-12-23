#!/usr/bin/env bash
# Set up Cellmate on a Raspberry Pi Zero 2 W running Raspberry Pi OS Lite (Bookworm or newer).
# Re-runnable. Uses sudo for apt, the API key file and the systemd units.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

echo "==> System packages (sudo may ask for your password)"
sudo apt-get update
# numpy, cryptography, gpiozero and lgpio come prebuilt from apt; building them on a Zero takes ages.
sudo apt-get install -y python3-venv python3-pip python3-numpy python3-cryptography \
  python3-gpiozero python3-lgpio libportaudio2 alsa-utils git

echo "==> Python environment"
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install --no-deps -e .
.venv/bin/pip install "sounddevice>=0.4.6" "websockets>=13"
mkdir -p var
chmod 700 var

echo "==> OpenAI API key"
ENV_FILE=/etc/cellmate/openai.env
if sudo test -f "$ENV_FILE"; then
  echo "Already set in $ENV_FILE"
else
  read -rsp "Paste your OpenAI API key (hidden; Enter to skip): " KEY
  echo
  if [ -n "$KEY" ]; then
    sudo install -d -m 755 /etc/cellmate
    printf 'OPENAI_API_KEY=%s\n' "$KEY" | sudo tee "$ENV_FILE" >/dev/null
    sudo chmod 600 "$ENV_FILE"
    echo "Saved to $ENV_FILE (readable by root only)"
  fi
fi

echo "==> systemd units"
for unit in cellmate-pi.service cellmate-chisme.service cellmate-chisme.timer; do
  sed -e "s|@ROOT@|$ROOT|g" -e "s|@USER@|$USER|g" "systemd/$unit" \
    | sudo tee "/etc/systemd/system/$unit" >/dev/null
done
sudo systemctl daemon-reload

cat <<EOF

Installed. Next:
  .venv/bin/cellmate-pi audio      # dial tone in the earpiece, then record and play back
  .venv/bin/cellmate-pi gpio       # lift the handset and dial a few digits
  sudo systemctl enable --now cellmate-pi && journalctl -u cellmate-pi -f
  sudo systemctl enable --now cellmate-chisme.timer   # daily Party Line gossip at 7:00
EOF
