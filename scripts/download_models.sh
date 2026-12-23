#!/usr/bin/env bash
# Download the models Cellmate needs into ./models. Run once, online.
#
# Override any choice with an environment variable, e.g.
#   LLM_REPO=unsloth/gemma-3-4b-it-GGUF ./scripts/download_models.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
[ -x "$PY" ] || PY=python3
mkdir -p models/whisper

LLM_REPO="${LLM_REPO:-nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB}"
LLM_QUANT="${LLM_QUANT:-Q4_K_M}"
VOICE="${VOICE:-en_US-lessac-high}"
WHISPER="${WHISPER:-base.en}"

download_party_line_voices() {
  echo "==> Party Line Piper voices"
  ORT_DISABLE_TELEMETRY=1 "$PY" - <<'EOF_PARTY'
import subprocess
import sys
from pathlib import Path
from tomllib import load

with open("config/party_line.toml", "rb") as fh:
    characters = load(fh)["character"]
for voice in sorted({Path(row["voice"]) for row in characters if row["enabled"]}):
    subprocess.run(
        [sys.executable, "-m", "piper.download_voices", "--data-dir", str(voice.parent), voice.stem],
        check=True,
    )
EOF_PARTY
}

if [ "${1:-}" = "--party-line-only" ]; then
  download_party_line_voices
  exit
fi

echo "==> Language model: $LLM_REPO ($LLM_QUANT)"
"$PY" - "$LLM_REPO" "$LLM_QUANT" <<'EOF'
import sys, pathlib
from huggingface_hub import hf_hub_download, list_repo_files
repo, quant = sys.argv[1], sys.argv[2]
files = [f for f in list_repo_files(repo) if f.endswith(".gguf") and quant.lower() in f.lower()]
if not files:
    sys.exit(f"No {quant} .gguf in {repo}")
path = pathlib.Path(hf_hub_download(repo, files[0], local_dir="models"))
link = pathlib.Path("models/llm.gguf")
link.unlink(missing_ok=True)
link.symlink_to(path.name)
print(f"   models/llm.gguf -> {path.name}")
EOF

echo "==> Piper voice: $VOICE"
"$PY" -m piper.download_voices --data-dir models "$VOICE"
download_party_line_voices

echo "==> Kokoro v1.0 (kokoro-onnx release model-files-v1.0; pinned, SHA-256 checked)"
# Sizes/SHA-256 recorded when the assets were first fetched (GitHub publishes no digests for them).
KOKORO_BASE="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
mkdir -p models/kokoro
while read -r name sha; do
  f="models/kokoro/$name"
  if [ -f "$f" ] && echo "$sha  $f" | sha256sum -c --quiet - 2>/dev/null; then
    echo "   $name ok"; continue
  fi
  curl -fL --retry 3 -o "$f.part" "$KOKORO_BASE/$name"
  echo "$sha  $f.part" | sha256sum -c --quiet - || { rm -f "$f.part"; echo "checksum mismatch for $name"; exit 1; }
  mv "$f.part" "$f"; echo "   $name downloaded and verified"
done <<'EOF_KOKORO'
kokoro-v1.0.onnx 7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5
kokoro-v1.0.int8.onnx 6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb
voices-v1.0.bin bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d
EOF_KOKORO

echo "==> Whisper: $WHISPER"
"$PY" - "$WHISPER" <<'EOF'
import sys
from faster_whisper import WhisperModel
WhisperModel(sys.argv[1], device="cpu", compute_type="int8", download_root="models/whisper")
print("   cached in models/whisper")
EOF

echo "Done. Everything needed to run offline is in ./models"
