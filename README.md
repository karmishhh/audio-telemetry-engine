# Audio Telemetry Engine

**Clean up, measure and understand speech audio before it reaches a speech recogniser, live or from files.**

[![CI](https://github.com/karmishhh/audio-telemetry-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/karmishhh/audio-telemetry-engine/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue.svg)
![No PyTorch needed](https://img.shields.io/badge/runtime-onnxruntime%2C%20no%20PyTorch-green.svg)

![Audio Telemetry Studio: a noisy two-person call cleaned by DeepFilterNet3, with before/after spectrograms, speaker timeline and per-speaker pitch](docs/images/studio.png)

Voice products (call-centre analytics, meeting assistants, voice bots) all start with the same
messy step: audio arrives in odd formats (headerless G.711 phone audio, browser WebM, MP3),
with noise, echo and clipping, and nobody can say how bad it is or whether cleaning it helps.

This engine does that step as one modular pipeline, with a REST + WebSocket service and a web
dashboard on top. It runs on a laptop CPU. The core needs no PyTorch and no system ffmpeg.

## What it does

| | |
|---|---|
| **Detects the format** | WAV, FLAC, Ogg/Opus, WebM, MP3, MP4, AIFF, and **headerless** μ-law / A-law / PCM phone audio, recognised by how predictable each reading of the bytes is |
| **Measures quality** | blind SNR, noise floor, clipping, dead air, echo (RT60), real bandwidth, and DNSMOS (Microsoft's learned quality score), before and after |
| **Removes noise** | three swappable models: GTCRN (tiny), RNNoise (lowest latency) and DeepFilterNet3 (best quality), all able to run **live** |
| **Finds speech and speakers** | Silero VAD, speaker diarization with automatic speaker counting, pitch, voice class and speaking rate per speaker |
| **Exports** | 12 presets: WAV, FLAC, G.711 μ-law / A-law at 8 kHz, Opus, MP3, speech-only |
| **Serves it** | FastAPI: batch REST jobs, and a WebSocket that cleans a live stream and sends back audio plus telemetry every few hundred ms |
| **Shows it** | *Audio Telemetry Studio*, a React dashboard: drag in a file or talk into your mic, A/B the result, watch spectrograms and latency live |

## What we learned building it

Every design choice was measured. The full write-up is in [docs/benchmarks.md](docs/benchmarks.md).
The highlights:

- **Noise removal makes Whisper worse.** 5,280 decodes across real noise types and SNRs:
  word error rate went from 12.6 % on raw audio to 17–21 % on cleaned audio, and no cleaner
  helped in any condition. A larger model (`large-v3-turbo`) shows the same thing. A trained
  router learned to *leave the audio alone*, and mixing back 75 % of the raw audio removes the
  penalty. Clean audio for people; mostly raw audio for the recogniser.
- **But it does help finding speech.** Cleaned audio cuts voice-activity errors by up to 3.9
  points in noise and 1.8 points on real meetings (AMI). So the pipeline finds speech on the
  cleaned audio and matches voices on the raw audio.
- **Counting speakers, fixed.** The off-the-shelf clusterer turned a 3–4 person meeting into
  ~120 "speakers" (68.7 % DER). A retuned threshold plus a merge pass over whole clusters,
  chosen with each meeting series held out in turn, brought it to 26.3 %.
- **Live with low delay.** ≈ 26 ms added with RNNoise and ≈ 37 ms with DeepFilterNet3 on an
  M1 MacBook Air, including the network round trip. DeepFilterNet3 was converted to a
  one-frame-at-a-time ONNX model so it can stream without PyTorch; it matches the original to
  63 dB.

## Quickstart

Needs Python 3.11 with [uv](https://docs.astral.sh/uv/), and Node ≥ 20 for the dashboard.
Tested on macOS (Apple Silicon); Linux should work the same.

```bash
git clone https://github.com/karmishhh/audio-telemetry-engine.git
cd audio-telemetry-engine
make setup       # Python env + the engine, API, RNNoise and diarization extras
make models      # ~46 MB of ONNX models, checksum-verified
make ui          # build the dashboard
make serve       # open http://127.0.0.1:8000  (API docs at /docs)
```

Optional, for the best noise removal (installs PyTorch once, ~2 GB, then converts the model to ONNX):

```bash
make setup-dfn
```

Or with Docker: `docker compose up --build`, then open http://127.0.0.1:8000.

### Try it

```bash
make samples                                              # demo files: noisy, echoey, clipped, phone audio
.venv/bin/ate-probe samples/noisy_ulaw_8k.ulaw            # JSON report: codec, quality, speech
.venv/bin/ate-probe samples/noisy_pink_5db_16k.wav --enhancer rnnoise --export wav_16k_pcm16 -o clean.wav
```

```bash
curl -F file=@samples/demo_call_noisy.wav \
     -F 'config={"enhancer":"deepfilternet3","diarization":true}' \
     http://127.0.0.1:8000/v1/process
```

In the dashboard, the **Live** tab streams your microphone through the server and back; pick an
enhancer and switch it mid-stream. **Monitor** groups [external HTTP tracks](docs/api.md#monitor-external-audio-over-http)
by source. Click a pause, overlap or clipping event to compare levels across
tracks. To [review completed calls](docs/api.md#inspect-levels-and-revisit-a-completed-call)
on a trusted local server, start it with `ATE_MONITOR_HISTORY_S=3600 make serve`.
This enables shared, in-memory measurements for up to one hour of each call.
History is off by default. Audio recording and session reports require a
separate opt-in from the publisher.

### Run the tests

```bash
make testdata    # a few real speech clips (+ macOS `say` voices)
make test        # 205 backend tests; tests needing models or clips skip if they are missing
make lint
cd frontend && npm test
```

## How it works

```mermaid
flowchart LR
    IN[file bytes or live stream] --> DET{detect format}
    DET --> DEC[decode to mono float]
    DEC --> PRE[quality: before]
    PRE --> ENH{{noise removal<br/>GTCRN · RNNoise · DFN3}}
    ENH --> VAD[find speech]
    DEC -. raw audio .-> DIA
    VAD --> DIA[who spoke when]
    DIA --> PRO[pitch · voice class · rate]
    PRO --> POST[quality: after]
    POST --> REP[(JSON report)]
    ENH --> EXP[export]
```

Each stage declares what it needs and what it produces; the pipeline checks the wiring when it
is built, refuses two noise removers in one chain, and times every stage. Details:
[docs/architecture.md](docs/architecture.md).

## Documentation

| | |
|---|---|
| [docs/architecture.md](docs/architecture.md) | code layout, design decisions, how each stage works, dashboard design notes, hardware notes |
| [docs/benchmarks.md](docs/benchmarks.md) | every experiment: enhancer quality, ASR impact, the router, VAD/diarization on synthetic data and real AMI meetings, speaker counting |
| [docs/api.md](docs/api.md) | REST and WebSocket reference, live latency, settings, Docker |
| [benchmarks/](benchmarks/) | the raw result tables |
| [THIRD_PARTY.md](THIRD_PARTY.md) | the models and datasets used, and their licences |

## Project layout

```
src/audio_telemetry/   the engine: core/ (pipeline), processors/ (each stage), api/ (FastAPI), stream.py (live)
frontend/              Audio Telemetry Studio (React + TypeScript + Vite)
scripts/               model download, benchmarks, training, DFN3 ONNX export, stream client
tests/                 unit tests on synthetic audio + integration tests on real speech
benchmarks/            result tables
docs/                  documentation
```

## Limitations

- Speaker counting is good on meetings but can merge two very similar voices; pass
  `num_speakers` when you know it (e.g. 2 for a call).
- Voice class (male / female / unknown) comes from pitch only. It describes a voice, not a
  person's gender, and is meant for aggregate analytics.
- Speaking rate undercounts fast connected speech by about 20 %.
- Benchmarks come from one machine, LibriSpeech, synthetic mixes and 16 AMI meetings. Treat
  them as relative.
- NVIDIA Sortformer diarization is wired in but untested (it needs a CUDA GPU).

## License

Apache-2.0, see [LICENSE](LICENSE). The pretrained models are downloaded separately and keep
their own licences, listed in [THIRD_PARTY.md](THIRD_PARTY.md).
