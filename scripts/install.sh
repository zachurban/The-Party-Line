#!/usr/bin/env bash
# Cellmate installer for Ubuntu 22.04/24.04 or Debian 12 on an Intel NUC (x86-64).
# Run from the repository root:   ./scripts/install.sh
# Safe to re-run. Needs internet only during install; Cellmate runs offline.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
USER_NAME="${SUDO_USER:-$USER}"
THREADS="$(nproc)"
# llama.cpp is usually fastest with one thread per *physical* core
CORES="$(lscpu -p=core,socket 2>/dev/null | grep -v '^#' | sort -u | wc -l)"
[ "${CORES:-0}" -gt 0 ] || CORES="$THREADS"

echo "==> System packages"
sudo apt-get update -qq
sudo apt-get install -y -qq python3-venv python3-dev build-essential cmake git \
  libportaudio2 alsa-utils curl

echo "==> Groups (audio for the sound card, dialout for the Pico)"
sudo usermod -aG audio,dialout "$USER_NAME"

echo "==> Python environment"
PY=python3
if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
  # Ubuntu 22.04 ships Python 3.10; Cellmate needs 3.11+. Use deadsnakes.
  echo "    system Python is $(python3 -V 2>&1); installing Python 3.12 from deadsnakes"
  sudo apt-get install -y -qq software-properties-common
  sudo add-apt-repository -y ppa:deadsnakes/ppa
  sudo apt-get update -qq
  sudo apt-get install -y -qq python3.12 python3.12-venv python3.12-dev
  PY=python3.12
fi
"$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -e ".[voice,dev]" huggingface_hub

echo "==> llama.cpp (llama-server), built for this CPU"
if [ ! -x vendor/llama.cpp/build/bin/llama-server ]; then
  mkdir -p vendor
  [ -d vendor/llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp vendor/llama.cpp
  cmake -S vendor/llama.cpp -B vendor/llama.cpp/build -DGGML_NATIVE=ON -DLLAMA_CURL=OFF \
    -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build vendor/llama.cpp/build --target llama-server -j "$THREADS"
fi

echo "==> Models"
./scripts/download_models.sh

echo "==> Private memory directory"
mkdir -p var && chmod 700 var

echo "==> systemd services"
# Newer llama.cpp replaced --mlock with --load-mode mmap+mlock; use whichever
# this build understands.
if vendor/llama.cpp/build/bin/llama-server --help 2>&1 | grep -q -- '--load-mode'; then
  MLOCK="--load-mode mmap+mlock"
else
  MLOCK="--mlock"
fi
for unit in cellmate-llm cellmate; do
  sed -e "s#@ROOT@#$ROOT#g" -e "s#@USER@#$USER_NAME#g" -e "s#@THREADS@#$CORES#g" \
    -e "s#@MLOCK@#$MLOCK#g" \
    "systemd/$unit.service" | sudo tee "/etc/systemd/system/$unit.service" >/dev/null
done
sudo systemctl daemon-reload
sudo systemctl enable cellmate-llm
# The phone service is enabled at the end of setup (see docs/HARDWARE.md),
# once audio and the hook controller are configured.
sudo systemctl disable cellmate 2>/dev/null || true

cat <<EOF

Installed. Next:
  1. Set hardware.input = "serial" in config/cellmate.toml once the Pico is wired.
  2. sudo systemctl start cellmate-llm   (the phone service is enabled last: sudo systemctl enable --now cellmate)
  3. .venv/bin/cellmate doctor
  Logs: journalctl -u cellmate -f
  (Log out and back in once so the new group membership applies.)
EOF
