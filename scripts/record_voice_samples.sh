#!/usr/bin/env bash
# Record a few read-aloud sentences for the STT benchmark (scripts/bench_stt.py).
# Recordings go to RAM (/dev/shm) only and vanish on reboot; never commit audio.
#   usage: scripts/record_voice_samples.sh [alsa-device] [out-dir]
#   e.g.   scripts/record_voice_samples.sh plughw:1 /dev/shm/cellmate-voice
set -euo pipefail
DEV="${1:-default}"
OUT="${2:-/dev/shm/cellmate-voice}"
mkdir -p "${OUT:?}"
chmod 700 "${OUT:?}"
SENTENCES=(
  "Hi, it's me again. I had a pretty rough day at work."
  "My back is sore and I didn't sleep well last night."
  "Can you tell me a short story about the sea?"
  "I'm thinking about calling my sister on Sunday, but I'm nervous."
  "What's a good thing to cook for dinner tonight?"
  "Honestly, I just want to sit here quietly for a minute."
  "My appointment is at nine thirty on Thursday morning."
  "Forget this call."
)
i=0
for s in "${SENTENCES[@]}"; do
  i=$((i + 1))
  f=$(printf '%s/%02d' "${OUT:?}" "$i")
  printf '%s\n' "$s" > "$f.txt"
  echo
  echo "[$i/${#SENTENCES[@]}] Read this aloud, the way you'd talk on the phone:"
  echo "    $s"
  read -r -p "Press Enter, then speak (7 seconds)... " _
  arecord -q -D "$DEV" -f S16_LE -r 16000 -c 1 -d 7 "$f.wav"
done
echo
echo "Saved ${#SENTENCES[@]} recordings in ${OUT:?}"
