# Cellmate on an Intel NUC (offline backup design)

This is the original build: the phone is a USB peripheral, and a small PC next
to it runs the speech recognition, language model and voice. Nothing leaves the
machine, so there's no cloud, no account and no network connection. The current
design, with a Raspberry Pi Zero 2 W inside the phone, is in the
[main README](../README.md).

Hang up and the conversation is gone from memory, except for an optional
two-line encrypted note so it can pick up where you left off. Hold the red
button for five seconds and everything is erased.

## Outside Line

With the optional Outside Line enabled, dial 8 to call through your paired
cell phone. Incoming calls can be answered from the handset.
**Do not rely on Cellmate to call 911. Use your cell phone directly in an
emergency.** [Outside Line setup and test checklist](outside-line.md)

## How it works

```
 handset lifted ──► Pico (hook switch) ──USB serial──► cellmate run
                                                          │
   mic ─► handset jack / USB ─► voice endpointing ─► Whisper (speech → text)
                                                          │
                                         safety screen (plain code, runs first)
                                           │ crisis?  ──► scripted resources (988)
                                           ▼
                                   llama-server (local LLM, localhost only)
                                           │  streamed sentence by sentence
   earpiece ◄─ handset jack / USB ◄─ Piper or Kokoro (text → speech)
```

* **Half-duplex, like a slow phone call.** It speaks, then listens. Sentences
  are synthesized while the previous one is playing, so replies start quickly.
* **Safety doesn't depend on the model.** Every utterance passes a
  deterministic screen before the model sees it. Requests for self-harm
  methods never reach the model. Crisis disclosures get a scripted, spoken
  pointer to 988 / 911 first, and the rest of the call runs in a stricter
  safety mode with filtered output. See `cellmate/safety.py`.
* **Privacy by construction.** Transcripts live only in RAM for the length of
  a call. What survives (if anything) is encrypted, and the wipe destroys the
  key ("crypto-shredding"), which still works on SSDs where overwriting
  doesn't. See `cellmate/memory.py`.

## Quick start (any computer, no hardware)

```bash
git clone https://github.com/zachurban/The-Party-Line.git cellmate && cd cellmate
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/cellmate chat --echo      # text-mode call with a stand-in model
.venv/bin/pytest                    # no models needed (one optional test uses local Kokoro files)
```

To talk to a real model in text mode, run any `llama-server` on port 8080 and
drop `--echo`.

## On the phone (Intel NUC, Ubuntu 24.04)

```bash
./scripts/install.sh           # packages, venv, llama.cpp, models, systemd
.venv/bin/cellmate doctor      # checks models, server, audio, Pico, swap
sudo systemctl start cellmate-llm cellmate
```

Wiring the telephone is covered step by step in
[HARDWARE.md](HARDWARE.md).

## Commands

| | |
|---|---|
| `cellmate run` | the phone (audio + hook switch) |
| `cellmate chat [--echo]` | the same call, typed |
| `cellmate doctor [-v]` | check the install |
| `cellmate wipe` | erase memory (same as the red button) |
| `cellmate eval [--offline]` | run `data/eval/guardrails.jsonl` and write a report to review |

## Defaults

| Part | Default | Why |
|---|---|---|
| LLM | NVIDIA Nemotron 3.5 Bolt E4B, Q4_K_M (6.18 GB) | local conversational model, with thinking disabled for spoken replies |
| STT | faster-whisper `base.en`, int8 | ~0.6 s per turn on the NUC with no more errors than `small.en` on handset audio; `small.en` if accuracy suffers |
| TTS | Piper `en_US-lessac-high` | CPU-based speech synthesis, with Kokoro `am_adam` available |

Any GGUF model works: `LLM_REPO=... ./scripts/download_models.sh`. Run
`cellmate eval` after switching and read the report before trusting it.

## Personality

Cellmate talks like a decent American fellow from the 1940s and '50s: warm,
witty and easygoing, curious about ordinary things, practical, fond of honest
work and a good story. It has a playful streak but turns sincere when a
conversation gets serious, gives people the benefit of the doubt without being
gullible, and is never a flatterer: a good friend tells you when you're about
to do something foolish. Period expressions ("Well," "Say," "Good heavens")
are meant to be used lightly, at most one per reply.

It is an A.I. in an old telephone with that personality, not a person, an
actor or someone from the past: it must not invent memories, a biography or
movie quotes. The persona is the WHO YOU ARE section of
`assets/system_prompt.md`; the HONESTY section (A.I., not a therapist, danger
means 988) is unchanged beside it. Greetings match: the first call opens with
"Well, hello there. I'm Cellmate...", returning calls rotate a few short ones
("Say, Sam, good to hear from you.").

To check the style after changing the prompt, run the 25-prompt set (15
everyday, 5 emotional, 5 persona traits) and read the flagged replies:

```bash
.venv/bin/python scripts/style_check.py --out /dev/shm/style.jsonl
```

## Voice

The shipped configuration selects **Piper** for faster replies on the NUC.
**Kokoro** is also available. Both run offline on the CPU. To switch voices,
change `tts.backend` in `config/cellmate.toml` and restart Cellmate.

```toml
[tts]
backend = "kokoro"            # or "piper"
kokoro_model = "models/kokoro/kokoro-v1.0.int8.onnx"   # or kokoro-v1.0.onnx (FP32)
kokoro_voices = "models/kokoro/voices-v1.0.bin"
kokoro_voice = "am_adam"
kokoro_speed = 1.0            # 0.5-2.0
onnx_intra_op_threads = 4
onnx_inter_op_threads = 1
onnx_allow_spinning = false
sentence_gap_s = 0.03         # added between sentences after trimming the voice's own silence
```

**Provisioning (once, online).** `./scripts/download_models.sh` fetches the
Kokoro v1.0 FP32 and INT8 models and the voices file from the pinned
`kokoro-onnx` release `model-files-v1.0` and checks each SHA-256; it also
fetches Piper, Whisper and the LLM. Nothing is ever downloaded at runtime:
missing files are an error that names the script. `cellmate doctor` checks the
model, voices file, chosen voice, ONNX Runtime and the bundled espeak-ng.

**Choosing a voice.** Listen through the handset, not the NUC's speakers:

```bash
.venv/bin/python scripts/audition_voices.py                    # Piper + 7 Kokoro voices, then speeds
.venv/bin/python scripts/audition_voices.py --speeds-only am_adam
.venv/bin/python scripts/audition_voices.py --compare-models am_adam   # FP32 vs INT8
```

Then set `kokoro_voice` / `kokoro_speed` and restart.

**Handset audio.** Input and output are set separately (`audio.input_device`,
`audio.output_device`) by exact name, `hw:CARD=<id>`, or a unique substring;
see `cellmate doctor` for the list. A configured device that isn't present is
a startup error, never a fallback to the NUC's speakers or HDMI. The analog
handset in the front jack uses `"default"` after `scripts/use_hw_audio.sh`; a
USB handset is selected by its name (docs/HARDWARE.md §7). Audio plays through
one persistent stream at 48 kHz with a single band-limited resample, sentences
back to back, and the mic stays closed until 150 ms after the last sample has
actually played.

**Performance on the reference NUC** (i5-8259U, details and commands in
[docs/BENCHMARKS.md](BENCHMARKS.md)): end of speech to first audio is
3.78 s median with Kokoro INT8 against 3.14 s with Piper; synthesizing the
first sentence takes about 1.1 s while the language model is still
generating, against about 0.1 s for Piper. The CPU is the limit: Kokoro and the
LLM share four cores.
