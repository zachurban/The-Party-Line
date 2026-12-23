# Benchmarks

All numbers measured on the reference NUC (i5-8259U, 4 cores / 8 threads, AVX2, no
AVX-512/VNNI, 31 GB RAM, Ubuntu 22.04), Qwen3-4B-Instruct-2507 Q4_K_M on llama-server
(`-np 1`, 4 threads, performance governor), faster-whisper base.en int8, handset in the
front headset jack. Commands are in the sections below; raw per-turn JSON lines are not
committed.

## End-to-end turn benchmark

`scripts/bench_pipeline.py` feeds recordings of a real voice (NN.wav + NN.txt, from
`scripts/record_voice_samples.sh`) through the real endpointer in real time, then STT,
the LLM with prompt pre-read, TTS and playback through the configured output device.
Memory is off. It logs the same stages as `turn ms` plus LLM generation tokens/s,
playback underruns, silent gaps inside a reply, CPU, RSS and temperature.

The replay benchmark warms TTS before sampling and primes each call before playing
the input clips. It measures a controlled warm-call workload. Rapid redial and
first pickup during boot need separate live checks. Turn records distinguish
audio output, no audio, and STT drops. Only turns that reach the output callback
have a first-audio total. When PortAudio reports a valid DAC timestamp,
`total_to_dac` estimates when the first samples reach the DAC. Acoustic onset
and the start of meaningful speech still require handset listening.

    .venv/bin/python scripts/bench_pipeline.py /dev/shm/cellmate-voice --turns 32 --label NAME --out /dev/shm/NAME.jsonl

### Baseline: Piper (before the Kokoro migration, commit 109cf9f)

32 turns, 8 calls of 4 turns, en_US-lessac-medium, 22.05 kHz.

| Stage | median | p95 |
|---|---|---|
| end-of-turn wait (eos_wait) | 720 ms | 720 ms |
| STT (stt) | 574 ms | 1008 ms |
| time to first token (ttft) | 808 ms | 5090 ms |
| first chunk written (first_sentence) | 820 ms | 2148 ms |
| first chunk synthesised (first_tts) | 93 ms | 267 ms |
| playback start (audio_start) | 2 ms | 3 ms |
| **end of speech to first audio (total)** | **3144 ms** | **7628 ms** |
| LLM generation during the turn | 8 tok/s | 9 tok/s |
| prompt tokens processed (prompt_n) | 18 | 27 |
| playback underruns per turn | 0 | 1 |
| silent gaps inside a reply | 15 ms | 1314 ms |
| CPU package temperature | 92 °C | 100 °C |

The CPU package runs at 89-100 °C under this load and records thermal-throttle events.

## Kokoro migration (step 6)

### Synthesis alone and under LLM load: `scripts/bench_tts.py`

    .venv/bin/python scripts/bench_tts.py                 # FP32/INT8 x 1/2/4 intra-op threads
    .venv/bin/python scripts/bench_tts.py --concurrent-only --threads 2 --cpus 2,3 --llm-url http://127.0.0.1:18080

Voice am_adam, speed 1.0, 5 repetitions per cell, CPUExecutionProvider, 1 inter-op
thread, sequential, ORT_ENABLE_ALL, spinning off; all read back from the session and
confirmed (process thread count rises by one per extra intra-op thread). "Short" is
"That sounds really hard."; "typical" is a 5.0 s sentence. Concurrent = llama-server
generating a long reply at the same time.

| Model | intra-op | Short alone | Short concurrent | Typical RTF alone / concurrent | LLM tok/s concurrent |
|---|---|---|---|---|---|
| FP32 | 1 | 1681 ms | 2961 ms | 0.92 / 1.88 | 8.4 |
| FP32 | 2 | 1009 ms | 2013 ms | 0.59 / 1.07 | 8.0 |
| FP32 | 4 | 753 ms | 1391 ms | 0.40 / 0.72 | 7.9 |
| INT8 | 1 | 1486 ms | 3241 ms | 0.82 / 1.81 | 8.3 |
| INT8 | 2 | 905 ms | 1889 ms | 0.50 / 1.04 | 8.2 |
| INT8 | 4 | 746 ms | 1326 ms | 0.38 / 0.71 | 7.9 |

INT8 is only ~5% faster than FP32 on this AVX2 CPU without VNNI.

Physical-core splits (CPUs 4-7 are hyperthread siblings of cores 0-3), test llama-server
on another port, TTS intra-op 2:

| Split | LLM alone | Short concurrent FP32 / INT8 | Typical RTF FP32 / INT8 | LLM tok/s concurrent |
|---|---|---|---|---|
| LLM -t 3 on CPUs 0-2, TTS on 3,7 | 9.3 tok/s | 2033 / 1801 ms | 1.10 / 0.99 | 8.4 / 8.3 |
| LLM -t 2 on CPUs 0,1, TTS on 2,3 | 7.9 tok/s | 1207 / 1099 ms | 0.66 / 0.61 | 6.8 / 6.9 |

### End to end: `scripts/bench_pipeline.py`, 32 turns each

    .venv/bin/python scripts/bench_pipeline.py /dev/shm/cellmate-voice --turns 32 --label kokoro-int8-t4 \
        --set tts.backend=kokoro --set tts.kokoro_voice=am_adam \
        --set tts.kokoro_model=models/kokoro/kokoro-v1.0.int8.onnx --set tts.onnx_intra_op_threads=4

| Metric | Piper (baseline) | Kokoro FP32, 4 thr | Kokoro INT8, 4 thr | Kokoro INT8, 2+2 split |
|---|---|---|---|---|
| first_tts median / p95 | 93 / 267 ms | 1182 / 2298 ms | 1073 / 2416 ms | 1034 / 2615 ms |
| end of speech to first audio, median / p95 | 3144 / 7628 ms | 3978 / 7929 ms | 3782 / 8012 ms | 5010 / 11151 ms |
| LLM tok/s during turns (median) | 8.25 | 7.65 | 7.68 | 5.90 |
| playback underruns per turn, median / max | 0 / 2 | 1 / 6 | 1 / 6 | 1 / 5 |
| turns with an in-reply gap > 200 ms | 9/32 | 9/32 | 9/32 | 15/32 |
| peak RSS of the Cellmate process | 637 MB | 1009 MB | 731 MB | 782 MB |
| CPU package temperature, median of turn maxima | 92 °C | 96 °C | 95 °C | 95 °C |

The p95 of first audio is dominated in every configuration, Piper included, by a slow
time-to-first-token on some turns (ttft p95 3.3-5.1 s), not by TTS.

## Long calls: sliding window vs token budget

One continuous 32-turn call (`--turns-per-call 32`), Kokoro INT8, 4 threads.

    .venv/bin/python scripts/bench_pipeline.py /dev/shm/cellmate-voice --turns 32 --turns-per-call 32 --label long

| | Old: last 12 exchanges | New: 6000-token budget |
|---|---|---|
| time to first token, turns 1-12, median / max | 928 / 1160 ms | 868 / 1038 ms |
| time to first token, turns 13-32, median / max | 10306 / 24117 ms | 1282 / 1900 ms |
| time to first token, whole call, p95 | 14485 ms | 1800 ms |
| end of speech to first audio, whole call, median / p95 | 5230 / 18586 ms | 4450 / 7576 ms |

With the sliding window, every turn after the 12th changed the prompt's prefix, so
each pre-read re-read the whole history (822-898 tokens, 26-30 s) and the next turn
waited behind it. llama-server does not stop processing a prompt when its client
disconnects, and `--cache-reuse` did not reuse the shifted history on this build, so
the fix avoids long re-reads instead of interrupting them. A 32-turn call reaches
about 1900 cached tokens, well under the budget, so no trim happened in this run.

## First sentence alone, then continue (tried, not kept)

Generate only the first sentence (stop the stream at its end), synthesize it with the
CPU to itself, then request the continuation as an assistant prefill while it plays.
32 turns each, calls of 4:

| | Current (one stream) | First sentence alone |
|---|---|---|
| end of speech to first audio, median / p95 | 3756 / 7825 ms | 3782 / 7026 ms |
| first_tts median / p95 | 1202 / 3424 ms | 1156 / 2796 ms |
| underruns per turn, median / p95 | 2 / 7 | 1 / 5 |
| turns with an in-reply gap > 200 ms | 9/32 | 20/32 |
| in-reply gap, p95 | 1640 ms | 2819 ms |

No gain in first audio, and far more audible gaps: the continuation (re-reading the
prefill, then generating) is not ready when the short first sentence ends. Not kept.

## Phonemizer backend reuse

kokoro-onnx builds a new espeak backend per sentence. Reusing one: first-sentence
synthesis 654 ms (per call) vs 685 ms (reused), median of 30 interleaved runs each,
INT8, 4 threads: no measurable difference (the backend costs ~0.2 ms to build once the
library is loaded). Kept because it removes a log line per turn.
