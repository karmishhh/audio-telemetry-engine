# Architecture and design

How the engine is put together, and why. Measurements behind these choices are in [benchmarks.md](benchmarks.md).

## Pipeline

```mermaid
flowchart LR
    A[bytes + filename/hints] --> D{detect}
    D -->|magic / header| H[WAV · AU · FLAC · OGG · WebM · MP3 · MP4 · AIFF]
    D -->|no header| R[LPC prediction-gain scorer<br/>μ-law · A-law · s16le · s16be]
    H & R --> DEC[decode<br/>soundfile → PyAV fallback]
    DEC --> STD[mono float32 @ working rate]
    STD --> PRE[diagnostics: pre<br/>SNR · clip · RT60 · DNSMOS]
    DEC -. native rate .-> ENH
    PRE --> ENH{{enhancer — exactly one<br/>GTCRN · RNNoise · DFN3}}
    ENH --> VAD[Silero VAD]
    VAD --> DIA[diarization<br/>Sortformer → sherpa-onnx → single]
    DIA --> PRO[profiling<br/>F0 · gender · syll/s]
    PRO --> POST[diagnostics: post + Δ]
    POST --> REP[(PipelineReport JSON)]
    ENH --> EXP[export<br/>WAV · FLAC · G.711 · Opus · MP3]
```

Every stage declares `requires`/`provides`. The pipeline validates the wiring at build time,
refuses two enhancers in one chain (stacked denoisers compound artifacts), and records
per-stage milliseconds plus the overall RTF. Model loading happens in each stage's
`prepare()` hook, which runs before timing starts. It is reported separately as `setup_ms`,
so a cold CLI run and a warm server report the same per-stage latency and RTF.

## Layout

```
src/audio_telemetry/
  config.py            env-driven settings (ATE_*)
  logs.py              structured JSON logging (stdlib only)
  schemas.py           Pydantic: CodecInfo (+UI badge), ExportSpec/presets, QualityReport, telemetry
  synth.py             deterministic synthetic speech / noise / reverb for tests & benchmarks
  cli.py               ate-probe
  core/
    audio.py           AudioSignal (float32, mono/multi-ch, soxr resampling)
    pipeline.py        Stage ABC, requires/provides validation, exclusive groups, per-stage ms + RTF
    orchestrator.py    PipelineConfig → Pipeline → PipelineReport (the UI's JSON contract)
    resample.py        ~1 ms integer-ratio streaming FIR resampler for the live path
  stream.py            StreamSession: transport-agnostic live enhance + VAD + telemetry
  processors/
    g711.py            vectorised NumPy μ-law/A-law codec
    codec.py           detection cascade, decode, ingest(), export(), DecodeStage
    diagnostics.py     SNR, clipping, silence, RT60, bandwidth, SI-SDR, DiagnosticsStage
    dnsmos.py          DNSMOS P.835 (SIG/BAK/OVRL) via onnxruntime
    vad.py             Silero VAD v5 (ONNX), streaming-safe, Silero hysteresis rules
    enhancer.py        Enhancer strategy + registry: GTCRN (ONNX), RNNoise (C), DeepFilterNet3
    diarization.py     Sortformer / sherpa-onnx / single-speaker backends + auto fallback
    profiling.py       vectorised YIN F0, fused gender estimate, syllable-rate estimator
    gender.py          TitaNet embedding → gender linear probe (weights: models/gender/*.json)
    spectral.py        fixed-scale log-mel (offline + streaming), waveform peaks
  api/
    app.py             lifespan warm-up, readiness, CORS, JSON access logs, ops endpoints
    rest.py            /v1/process, /v1/jobs/*, /v1/probe, /v1/transcode, /v1/presets
    ws.py              /v1/stream WebSocket protocol
    workers.py         process pool for batch jobs (keeps live streams off the GIL)
    jobs.py            in-memory LRU + TTL job store
scripts/               download_models.py, fetch_test_audio.py, train_gender_head.py,
                       benchmark.py, stream_client.py, generate_samples.py
tests/                 unit tests on synthetic audio + integration tests on real speech
                       (tests/data, fetched; skipped when absent)
benchmarks/            results.md / results.json from scripts/benchmark.py
frontend/              Audio Telemetry Studio (React 19 + Vite 8 + Tailwind 4 + TypeScript)
  public/worklets/     capture.js (20 ms PCM chunks) · player.js (jitter buffer + latency cap)
  src/lib/             api.ts · live.ts (LiveSession) · audio.ts (PCM, mel, colormap; tested)
  src/components/      JobView, FilePanel, LivePanel, Waveform, Spectrogram, Charts
```

## Dependency decisions (keep the core torch-free)

| Need | Choice | Why not the alternative |
|---|---|---|
| Decode/encode WAV, FLAC, Ogg Vorbis/Opus, MP3, G.711-in-WAV, AU, AIFF | **soundfile** (bundles libsndfile 1.2) | No system libs needed on macOS, Windows or Linux |
| WebM/Opus (browser MediaRecorder), M4A/AAC, probing | **PyAV** (bundles libav*) | Avoids shelling out to `ffmpeg`/`ffprobe` and having to install them |
| Headerless G.711 | **own NumPy codec** | The detector has to decode every candidate law cheaply; it is checked against libsndfile's tables |
| Resampling | **soxr** | Faster and better than `scipy.signal.resample`, without pulling in torchaudio |
| Inference | **onnxruntime** | DNSMOS, Silero VAD and GTCRN all ship ONNX, so the core needs no PyTorch |
| Mel/F0/etc. | numpy/scipy | librosa adds numba/llvmlite for a few functions |

Heavy backends are optional extras: `rnnoise` (pyrnnoise), `dfn` (DeepFilterNet3 + torch),
`diar-onnx` (sherpa-onnx: pyannote segmentation + speaker embeddings + clustering, CPU),
and `diar-nemo` (NVIDIA Sortformer, best on a CUDA GPU).

### Models (`scripts/download_models.py`)

| File | Use | Size |
|---|---|---|
| `dnsmos/sig_bak_ovr.onnx` | DNSMOS P.835 SIG/BAK/OVRL | 1.2 MB |
| `dnsmos/model_v8.onnx` | DNSMOS P.808 (not wired up yet) | 225 KB |
| `vad/silero_vad.onnx` | Silero VAD v6.2 | 2.3 MB |
| `enhancers/gtcrn_simple.onnx` | GTCRN streaming speech enhancement | 535 KB |
| `diarization/pyannote_segmentation_3_0.int8.onnx` | pyannote 3.0 segmentation (sherpa-onnx export) | 1.5 MB |
| `diarization/nemo_en_titanet_small.onnx` | TitaNet-small speaker embeddings (diarization + gender) | 40 MB |
| `gender/titanet_gender_head.json` | gender linear probe, **trained here** (committed, 6 KB) | – |

DeepFilterNet3 weights are fetched by the `deepfilternet` package on first use (and baked
into the Docker image when `WITH_DFN=true`). `make setup-dfn` then converts them once into
`models/enhancers/dfn3_stream.onnx` (8.6 MB), a one-frame-at-a-time graph that runs without
PyTorch and can stream live; see "DeepFilterNet3 without PyTorch" under Speech enhancement. RNNoise weights are compiled into `pyrnnoise`.

## How detection works

1. **Hints**: `RawHints(codec=..., sample_rate=...)` from SIP/RTP callers always win.
2. **Headers**: RIFF `fmt` parsing (including WAVE_FORMAT_EXTENSIBLE, μ-law tag 7 and A-law tag 6), Sun `.snd`, `fLaC`, `OggS`, EBML, `ftyp`, `FORM`. MP3 sync needs **two consecutive valid frames**, because μ-law silence (`0xFF…`) also starts with `0xFFF`.
3. **Headerless**: each candidate (μ-law, A-law, s16le, s16be) is decoded and scored by **order-12 LPC prediction gain**, plus a byte-parity prior: the total-variation distance between the histograms of even and odd bytes separates 8-bit from 16-bit data. Decoding with the wrong law or byte order turns audio into near-white noise, so the correct reading wins by several dB. The extension (`.ulaw`, `.alaw`, Asterisk `.sln16`) acts as a prior, and the content overrides it when it disagrees strongly. All-silent streams are classified by their idle byte (`0xFF` for μ-law, `0xD5` for A-law).
4. **libav probe** as a last resort.

Raw streams carry no sample rate, so the reported `sample_rate_assumed=true` tells you a default was used.

## Diagnostics (all blind / reference-free)

- **SNR**: the noise floor starts as the mean power of the quietest 10% of frames and is then re-estimated from all frames within 3 dB of it (otherwise coloured noise biases SNR high). Frames above the floor + 3 dB count as active. It stays within ±1.5 dB of the true SNR from 5 to 30 dB for both white and pink noise on the synthetic test set.
- **Clipping**: looks for flat-top runs of 3 or more samples pinned at the peak, so it also catches audio that was clipped and then turned down.
- **Silence/dead air**: frames below max(noise + 6 dB, −55 dBFS). Reports the longest gap and flags pure digital silence.
- **RT60**: median slope of free-decay regions, extrapolated to −60 dB. Returns `null` with confidence `none` when the signal has too few decays to judge.
- **Effective bandwidth**: the highest frequency within 60 dB of the PSD peak. It exposes 8 kHz telephony audio that was upsampled to 16 kHz (about 3.9 kHz instead of 8 kHz).
- **DNSMOS** P.835 using the official calibration polynomials. Windows hop 4.5 s instead of the reference's 1 s (set `ATE_DNSMOS_HOP_S=1.0` to match the official numbers), run on 4 ONNX threads, and are capped in number so long files stay fast. DNSMOS is by far the most expensive diagnostic: about 170 ms per 9 s window on an M1.
- `compare(pre, post)` → `QualityDelta`, which the UI's before/after cards will use.

Blind SNR is not meaningful after aggressive gating: RNNoise drives pauses to digital
silence, which pins the estimate at its 80 dB cap. Use the DNSMOS BAK/OVRL deltas to compare
enhancers.

## Speech enhancement

| Backend | Native SR | Alg. latency | Runtime | Streaming | Best for |
|---|---|---|---|---|---|
| `gtcrn` | 16 kHz | 32 ms | onnxruntime (535 KB) | ✓ | lowest footprint, no PyTorch |
| `rnnoise` | 48 kHz | 20 ms (10 ms frame + 10 ms look-ahead) | C via ctypes | ✓ | live calls, steady noise |
| `deepfilternet3` | 48 kHz | 30 ms (10 ms frame overlap + 20 ms look-ahead) | onnxruntime (8.6 MB export); PyTorch fallback | ✓ with the ONNX export | non-stationary noise, best quality |

- **Native-rate feeding.** Each backend is fed from the decoded *native* signal resampled to its own rate, so a 48 kHz upload keeps its full band for DeepFilterNet3. The output is then resampled back to the working rate for VAD and diarization.
- **Sample-accurate alignment.** Measured delays are compensated: GTCRN by 256 samples, RNNoise by 960, DeepFilterNet3 (ONNX) by 1440. Tests assert that the output is within ±2 samples of the input and the same length.
- **Streaming = offline.** GTCRN, RNNoise and DeepFilterNet3 (ONNX) expose a `stream()` processor. Feeding it arbitrary chunk sizes gives bit-identical output to offline processing (tested), and the live WebSocket uses it.
- **DeepFilterNet3 without PyTorch.** The stock model runs a whole spectrogram at once. Its only links between frames are three short causal convolutions and three GRUs, so `scripts/export_dfn3_onnx.py` exports a step graph that takes one 10 ms frame plus those buffers and hidden states, and returns them updated. The STFT, feature normalisation, ERB mask and deep filter are reimplemented in numpy (`processors/dfn3_stream.py`). The result matches the PyTorch model to 63 dB SNR, with a fixed 1440-sample delay, at RTF 0.047 on one M1 core. Batch jobs use the same path when the export exists, so offline and live give the same audio.
- **Live quiet-input boost.** Offline, DeepFilterNet3's input is raised so its loudest 5 % sits at −20 dBFS (at most +30 dB), then scaled back (see the AMI section of [benchmarks.md](benchmarks.md)). Live, the boost tracks the loudest 5 % of the last 5 s. It rises at most 10 dB/s, so pauses don't pump room noise up. It drops at once if a frame would land above −10 dBFS. Each output hop is divided by the gain its own input got.
- **DeepFilterNet 0.5.6** imports a torchaudio module removed in torchaudio 2.2+. A tiny import shim (`_shim_torchaudio_backend`) restores it; it is only used for type hints in file-I/O helpers we don't call.

## VAD, diarization and speaker profiling

- **VAD**: Silero v6.2 ONNX with its stateful 512-sample + 64-context protocol, using the same hysteresis as `get_speech_timestamps` (threshold / threshold − 0.15, 250 ms minimum speech, 100 ms minimum silence, 30 ms padding). RTF is about 0.005 on an M1. Streaming output equals offline output for ragged chunk sizes (tested).
- **Diarization** resolves `auto` to Sortformer if NeMo and CUDA are present, otherwise sherpa-onnx (pyannote segmentation, TitaNet embeddings and clustering, CPU, RTF ≈ 0.05–0.08), otherwise single-speaker. A failure degrades with a note instead of failing the request. Turns are relabelled `SPEAKER_00…` in order of appearance. They are *not* trimmed to VAD speech: on real meetings that cost 10 points of DER (see the AMI section of [benchmarks.md](benchmarks.md)). With an enhancer on, VAD uses the enhanced audio but the diarizer uses the raw audio, which is measurably better whether or not the count is given (see [benchmarks.md](benchmarks.md)). The result carries a note saying so. Without `num_speakers`, the count is estimated in two passes: agglomerative clustering at a distance threshold of 0.9, then a merge pass over whole clusters (one mean voice embedding each): clusters at cosine similarity ≥ 0.75 merge, and clusters with under 2% of the speech join their nearest one. See [Estimating the speaker count](benchmarks.md#estimating-the-speaker-count). Very similar voices can merge (two macOS TTS female voices do), so still pass `num_speakers` when you know it (e.g. 2 for a call).
- **Gender** is a perceived *voice* class for analytics, not identity. It comes from median F0 (vectorised YIN, accurate to under 0.1% on constant-pitch tones) against a 165 Hz boundary; voices in the ~155–175 Hz overlap band are reported as `unknown`.

  An optional second cue, a logistic probe on TitaNet embeddings trained by `scripts/train_gender_head.py`, is **off by default** (`ATE_GENDER_EMBEDDING=true` turns it on). On LibriSpeech, the audiobook speech it was trained on, it scores 94–95% per utterance in speaker-disjoint CV (98.75% per speaker). It does not transfer. On real AMI meetings (16 speakers, far-field mic, many non-native speakers; `scripts/gender_ami.py`) it calls 83–91% of the men "female", and fusing it with pitch got 30 of 63 fifteen-second clips right (9 wrong, 24 unknown) against **57 of 63 for pitch alone** (3 wrong, 3 unknown). A live test (a man at 134 Hz, laptop mic, café noise) showed the same failure. The remaining pitch errors look like octave errors (two women measured at 76 and 83 Hz).

- **Speaking rate**: syllable nuclei per second of speech (peaks of the 300–2500 Hz energy that are voiced, at least 2 dB prominent and at least 100 ms apart). It tends to undercount fast connected speech by about 20–25%, which is a known limit of this method.

## Audio Telemetry Studio

**File mode.** Drag and drop any supported file. Headerless `.ulaw` / `.alaw` / `.raw` files reveal codec and sample-rate overrides. The results view shows:
- the detected-codec badge with the detector's evidence;
- DNSMOS SIG/BAK/OVRL gauges (dashed needle = input, solid = enhanced);
- before/after cards for SNR, noise floor, clipping, active speech, bandwidth (narrowband warning), RT60 and crest factor;
- the stage-by-stage latency bar with RTF and setup;
- synchronised raw-vs-enhanced waveforms with VAD shading, fixed-scale log-mel spectrograms (click to seek), and the speaker timeline with gender, F0 and syllable rate per speaker;
- a gap-free **A/B player** (keys `A`, `B`, `space`) and one-click export to any of the 12 formats, VAD-trimmed speech-only audio, or the JSON telemetry report.

**Live mode.** Choose the microphone, or *a file played as live* (the same capture path, handy for demos without a mic). You get:
- scrolling input and enhanced spectrograms, a rolling 20 s level chart (input, enhanced, noise floor, speech);
- level meters, a VAD lamp and event log;
- an **end-to-end latency estimate** (algorithmic + server buffer + measured RTT + playout buffer), per-interval stage cost, and server RTF.

The enhancer can be switched mid-stream. On stop, the session becomes a job with the full report and A/B audio. If diarization and gender/speaking-rate are enabled in the sidebar, they run on the recording after Stop, so the session report also gets the speaker timeline and per-speaker cards.

Design notes:
- **Canvas, not React, for high-rate graphics.** Spectrogram columns are blitted into an off-screen strip, one pixel per 10 ms frame. React re-renders only the coarse metric cards, about 4 times per second.
- **Browser DSP is off.** `echoCancellation`, `noiseSuppression` and `autoGainControl` are disabled, so the server-side enhancer is the only processing you hear and measure.
- **The AudioContext runs at 48 kHz,** which matches RNNoise natively, so the server doesn't resample. Firefox can't mix a mic and a context at different rates, so there it falls back to the device rate; the server resamples any rate.
- **The jitter buffer has a latency ceiling.** Testing in the browser showed a one-off startup burst could leave about 200 ms queued indefinitely. The player now skips back to its 30 ms target whenever more than 100 ms builds up, and reports underruns and skips.
- **Production:** `make ui && make serve` (or Docker) serves the built Studio from FastAPI at `/`, mounted after the API routes. The Docker image builds it in a `node:26-slim` stage.

## Hardware notes

- **M1 Air**: the whole CPU path (codec, diagnostics, VAD, RNNoise, GTCRN, DeepFilterNet3, sherpa-onnx diarization) runs well natively.
- **GTX 1060 (Pascal, sm_61)**: use it for NeMo Sortformer and GPU benchmarks. Install PyTorch from the **CUDA 12.6 (cu126)** wheel index. Newer CUDA builds have been dropping Pascal kernels, so check `torch.cuda.get_arch_list()` includes `sm_61`. 6 GB is enough for Sortformer inference.
- **Docker on a Mac is not a performance reference.** Inside Docker Desktop's Linux arm64 VM, onnxruntime is about 7× slower *per core* than native macOS on the same M1 (DNSMOS: 3.5 s vs 0.49 s per 9 s window, single-threaded). A 36 s file took 24 s in the container against 7 s natively. Develop and benchmark natively (`make serve`) or on a real Linux host; `ATE_ONNX_THREADS=8` recovers most of the gap in the VM.
- **NeMo Sortformer is untested on Apple Silicon.** Install `.[diar-nemo]` on the GTX 1060 box. `auto` only selects it when CUDA is available, and the model ID is configurable (`ATE_SORTFORMER_MODEL`).
- The only training (the gender probe) takes a few minutes on the M1 CPU. A cloud GPU is only useful for optional benchmark tables.
