# Design notes (NUC build)

These notes cover the offline Intel NUC build. The Raspberry Pi build is described in
[PI.md](PI.md); it shares the memory code and prompts explained here.

## Decisions

**The model runs as a separate local server (`llama-server`).** It loads
once at boot and stays warm. If inference crashes it restarts without taking
down the phone loop, and switching models is a config change. It binds to
127.0.0.1 only.

**Default model: Qwen3-4B-Instruct-2507 (Q4_K_M).** It's small enough for
CPU-only latency on a NUC, follows a long system prompt well, and is a
non-reasoning variant, so the caller doesn't sit through a silent "thinking"
pause. `llm.py` strips `<think>` blocks anyway in case a reasoning model is
swapped in. Mistral-7B-Instruct-v0.2, used in an earlier version, is two years older and
slower per unit of quality.

**No fine-tuning.** A clear system prompt, a deterministic safety layer, and an
eval loop get further faster. `data/eval/guardrails.jsonl` holds 96 boundary and
crisis prompts. A unit test requires every self-harm prompt in it to be caught by
code, and `cellmate eval` runs all of them through the real model to produce a
report for a human to review.

**Safety is code first, model second.** See the header of
`cellmate/safety.py`. Summary:

1. Every utterance is screened before the model sees it.
2. Method/means requests are answered with a script and never reach the model;
   they're redacted from the context of later turns too.
3. Crisis disclosures (self, someone else, harm to others, abuse) get a spoken
   script with 988 / 911 / the DV hotline, then the model follows up under
   stricter instructions, with its output filtered for means, amounts, and
   places.
4. Distress (hopeless, overwhelmed, etc.) adds a one-turn "slow down and
   check in" hint.
5. The screen errs toward false positives. The test suite pins both sides:
   real disclosures must trigger, and idioms like "this traffic is killing me"
   must not.

Running sample conversations through the screen found gaps ("driving my car off a
bridge", "a danger to myself tonight", "no one would notice if I died") and a
false positive ("I feel like I'm going to die during a panic attack"). All are
now covered by tests. Keyword screens will always have gaps, which is why the
model also gets safety instructions and why `cellmate eval` exists.

**Privacy.** Transcripts are RAM-only. In `summaries` mode, a 2–3 sentence
note and up to three self-stated profile facts (like a preferred name) are
saved per call, encrypted with Fernet. Saying "forget this call" skips the
save. `memory.mode = "off"` keeps nothing at all. The wipe overwrites and
deletes the key, then the data. Because SSD wear-leveling defeats overwriting,
destroying the key is what actually makes the data unrecoverable.

**AI disclosure.** The first call says plainly that Cellmate is an A.I. living
in the phone and that what's said stays there (the persona's greeting no longer
adds "not a therapist"; HONESTY makes the model say so whenever asked).
`safety.disclose_every_session` can add a reminder to every call; it is off in
the shipped config. Utah requires this kind of disclosure for mental-health
chatbots; review it before distributing Cellmate.

**Hardware via a Pico, not GPIO.** The NUC has no GPIO, so a Raspberry Pi
Pico reports switch edges over USB serial. Hold-to-wipe timing lives in Python
so it's testable.

**Voice: Kokoro by default, Piper as fallback.** Kokoro-82M (through
`kokoro-onnx`, ONNX Runtime on the CPU) sounds much more like a person on the
phone than Piper. Cellmate builds the ONNX session itself so threading is under
its control (4 intra-op threads, 1 inter-op, sequential, no spinning), passes
espeak-ng's library and data as explicit paths, and warms the model up at
startup. Kokoro shapes intonation per synthesized chunk, so the LLM stream is
cut only at real sentence ends (abbreviations, decimals and continuing
ellipses excepted), and the prompt asks for a short complete opening
sentence. The cost on the reference NUC is about 1 s of synthesis for the
first sentence while the LLM keeps generating, which puts median first audio
at 3.8 s against 3.1 s with Piper. INT8 and FP32 differ by ~5% on this CPU (no
VNNI); splitting cores between the LLM and TTS made things worse. Piper stays
one config line away. Neither engine, nor the phonemizer, makes network
calls; ONNX Runtime's own telemetry is disabled by `ORT_DISABLE_TELEMETRY`
before it loads, and the systemd units only allow 127.0.0.1.

**Persona.** The owner chose a character for Cellmate: a warm, witty, decent
American fellow from the 1940s and '50s, curious and practical, sincere when
things are serious, never a flatterer, honest about being an A.I. with no
past. It sits in WHO YOU ARE, directly above HOW YOU TALK; the identity and
safety rules moved to a HONESTY section beside it, and where the two overlap
both lines stay. Per-call parts of the system prompt still come last, so the
944-token fixed prompt is cached (and pre-warmed at service start, at pickup,
and after each hang-up summary).

The first style check (`scripts/style_check.py`, 25 prompts, before vs after)
found real gains and real overshoot. Gains: no invented "I remember the 1950s"
(the old prompt produced one), no flattery for "everyone says I'm a genius",
sincere replies to grief and job loss. Overshoot: "Well," opened 20 of 25
replies and 6 used two period expressions, which the persona forbids; one
reply drifted into dialect ("You seen a hawk... sayin' you saw it");
median length rose from 17 to 27 words; pushback on quitting a job to
day-trade was only a mild "You sure you're ready for the swings?"; and one
reply still claimed a personal habit ("I've always found..."). These need
prompt tuning; the checker makes that measurable.

**Half-duplex.** The mic is closed while Cellmate talks. That avoids needing
echo cancellation in a handset where the earpiece and mic sit inches apart.

## Verified on the NUC

Everything below has run on the reference NUC (i5-8259U, Ubuntu 22.04) with the
real models and the Opis handset in the front headset jack, not only in tests.
Numbers and commands are in [BENCHMARKS.md](BENCHMARKS.md).

* **Install and services.** `scripts/install.sh` builds llama.cpp, provisions
  every model with pinned checksums, and installs both units with the
  performance governor, `-np 1`, and the IP lock (`IPAddressDeny=any`,
  `IPAddressAllow=127.0.0.1`). The model server answers on 127.0.0.1:8080.
* **Real models end to end.** Qwen3-4B-Instruct-2507 Q4_K_M, faster-whisper
  base.en and Kokoro INT8 (am_adam) run together in `scripts/bench_pipeline.py`,
  which replays recordings of a real voice through the real endpointer in real
  time and plays every reply through the handset. A live voice test ran as well.
* **Prompt caching.** The system prompt is pre-warmed at pickup and every reply
  is pre-read while the caller talks: ordinary turns process 16-25 new tokens
  (`prompt_n`), the rest comes from the cache (`cache_n`).
* **Audio.** One persistent 48 kHz output stream, one band-limited resample,
  sentences back to back, and the mic hold-off timed from the end of real
  playback. Mic gain was set from measurements: at full boost the handset's
  bias clipped the ADC (80% of samples), +20 dB is clean.
* **Offline.** Connection traces of `cellmate run`, model load, warm-up,
  synthesis and the voice audition show inet traffic only to 127.0.0.1:8080 and
  Cellmate's own lock probe to 192.0.2.1 (an RFC 5737 address that is never
  routed). Two leaks were found and closed this way: faster-whisper resolving
  model names on huggingface.co, and onnxruntime's telemetry upload. Startup
  in a network namespace with no interfaces reaches "ready".
* **Long calls.** On the old 12-exchange sliding window, every turn after the
  12th re-read the whole history: time to first token rose from a median
  0.9 s to 10.3 s (max 24 s). With the token-budgeted history the same 32-turn
  call keeps a median of 1.3 s on those turns (p95 for the call 1.8 s), and
  first-audio p95 drops from 18.6 s to 7.6 s.
* **Dropped turns.** Short real replies such as "Thank you." and "Okay." are
  kept when Whisper's no-speech probability, log-probability and the
  utterance's loudness say it was speech; noise is dropped. Checked with the
  real Whisper model; every drop logs its scores, never the words.
* **Tried and not kept.** Generating the first sentence alone and continuing
  with a prefill gave no first-audio gain and more mid-reply gaps.

## Not done yet

* The Native Union POP Phone (USB-C handset) has not been tested yet.
* First-audio latency with Kokoro (median 3.8 s, p95 ~7-8 s) is above the
  3.5 s target. The remaining p95 is mostly first-sentence synthesis competing
  with the LLM for four cores (first_tts p95 2-3 s) and long first sentences.
* A trim of a very long call (over ~6000 tokens) is covered by tests but has
  not yet happened in a real call.
* A human review of `cellmate eval` output with the chosen model.
* Silero VAD (more robust than the energy endpointer in noisy rooms).
* Rotary-dial menu, opt-in check-in ring, barge-in.
