"""Cellmate: a private, offline voice companion built into a vintage telephone."""

import os as _os

# Never touch the network. huggingface_hub (used by faster-whisper) reads these when it is
# first imported, so they must be set here, before any cellmate module imports a model library.
_os.environ["HF_HUB_OFFLINE"] = "1"
_os.environ["TRANSFORMERS_OFFLINE"] = "1"
_os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
# onnxruntime (Piper's engine) otherwise uploads usage events to mobile.events.data.microsoft.com
# from a background thread ~20-30 s after a model loads. Its disable_telemetry_events() call
# does not stop this; the environment variable does.
_os.environ["ORT_DISABLE_TELEMETRY"] = "1"

__version__ = "2.0.0.dev0"
