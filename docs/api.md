# Service API

```mermaid
flowchart LR
    B[Browser / SIP bridge] -- "WS /v1/stream<br/>PCM · μ-law · A-law" --> M
    B -- "POST /v1/process" --> M
    subgraph container [api container · 1 uvicorn worker]
      M[event loop<br/>StreamSession per socket<br/>models warm in-process] --> J[(job store<br/>LRU + TTL)]
      M -- run_in_executor --> P1[batch worker 1]
      M -- run_in_executor --> P2[batch worker N]
      P1 & P2 --> J
    end
    J -- "GET /v1/jobs/{id}/audio · /visuals" --> B
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/process` | multipart `file` + `config` (PipelineConfig JSON) + optional `codec`/`sample_rate` hints → full report + `job_id` |
| `GET /v1/jobs/{id}` | stored report (batch or stream session) |
| `GET /v1/jobs/{id}/audio/{original\|enhanced\|speech}?preset=ulaw_8k` | A/B audio, transcoded on the fly to any of the 12 export presets |
| `GET /v1/jobs/{id}/visuals` | before/after waveform peaks and fixed-scale log-mel (base64 uint8), plus VAD/diarization timelines |
| `POST /v1/probe` | codec detection only |
| `POST /v1/transcode` | any input → any preset, no enhancement (e.g. browser WebM → G.711) |
| `GET /v1/presets`, `/v1/capabilities`, `/healthz`, `/readyz` | discovery and ops (`/readyz` returns 503 until models are warm) |

## WebSocket `/v1/stream`

1. Send `{"type": "start", "sample_rate": 48000, "encoding": "pcm_s16le", "enhancer": "rnnoise"}`. Encodings are `pcm_s16le`, `pcm_f32le`, `pcm_mulaw` and `pcm_alaw`, at any rate from 8 to 96 kHz.
2. Send binary audio chunks of any size. You receive enhanced audio back in the **same encoding and rate**, so a SIP bridge gets μ-law back.
3. Every `telemetry_interval_ms` of *audio* time you receive a `telemetry` message:
   - input/output level, noise floor and blind SNR;
   - VAD probability;
   - latency: algorithmic, buffered, per-stage ms and RTF;
   - 64-band log-mel columns for the live spectrogram.

   `vad` events (`speech_start` / `speech_end`) arrive as they happen.
4. `{"type": "config", "enhancer": "gtcrn"}` switches backends live. The outgoing model's buffered tail is flushed first, so no audio is dropped.
5. `{"type": "stop"}` returns a `summary` with VAD segments, pre/post quality (DNSMOS) and a `job_id` whose A/B audio and visuals are served by the REST endpoints.

   To include whole-recording analyses, add `"diarization": true`, `"profiling": true` and optionally `"num_speakers": 2` to the `start` message. They need the complete recording, so they run once after `stop`, in the batch worker pool, off the live sessions' event loop. The server sends a `status` message first, and the summary then carries `diarization`, `speakers` and `post_analysis_ms`. `"dnsmos": false` skips quality scoring.

DeepFilterNet3 streams when `models/enhancers/dfn3_stream.onnx` exists (`make setup-dfn` creates it). Without it, it is offline-only and is rejected for streaming with a clear error.

## Live latency (real-time paced client, M1 Air, `scripts/stream_client.py`)

| Path | Algorithmic | Buffered | RTT p50 / p95 | End-to-end |
|---|---|---|---|---|
| RNNoise, 48 kHz PCM | 20 ms | 0 ms | 6.3 / 7.2 ms | **≈ 26 ms** |
| RNNoise, G.711 μ-law 8 kHz | 23 ms | 0 ms | 6.5 / 7.4 ms | **≈ 29 ms** |
| GTCRN, 48 kHz PCM | 33.5 ms | ~6 ms | 5.3 / 13.2 ms | ≈ 45 ms |
| GTCRN, G.711 μ-law 8 kHz | 35 ms | ~6 ms | 5.1 / 11.1 ms | ≈ 46 ms |
| passthrough (VAD + telemetry only) | 0 ms | 0 ms | 3.5 / 4.6 ms | ≈ 4 ms |

Inside Docker on the same machine: RNNoise ≈ 26 ms, μ-law GTCRN ≈ 48 ms.

## Engineering notes (each found by measurement)

- **Streaming resampler latency.** soxr's HQ streaming mode holds back 66 ms at 8↔16 kHz and 137 ms at 8→48 kHz. A μ-law leg crosses two resamplers, which made RNNoise on G.711 audio add ~256 ms. The live path now uses a stateful integer-ratio Kaiser FIR (`core/resample.py`): 0.75–1.5 ms delay, ≥ 85 dB tone SNR, −81 dB alias rejection, bit-identical for any chunk size. soxr HQ is still used offline.
- **Batch jobs run in processes.** GTCRN and RNNoise run per-frame Python loops, so batch jobs in threads GIL-starved the live sockets. With 4 live streams plus 3 concurrent 60 s jobs:
  - live CPU cost rose from RTF 0.25 to 0.69;
  - stop-to-summary took about 13 s;
  - moving batch work to a spawn-based process pool brought these to RTF 0.37 and about 1.2 s.

  Live p95 RTT stayed under the 20 ms chunk interval throughout.
- **Cold start is separate from latency.** Models load in `Stage.prepare()` during lifespan warm-up, in the main process and in every batch worker. `setup_ms` is reported separately and is ≈ 0 for requests after boot.
- **One sherpa-onnx engine.** Changing `num_speakers` used to rebuild the diarizer (157 ms). It now calls `set_config()`, which takes microseconds.
- **Idle G.711 legs.** Alternating ±0 codes (`0xFF 0x7F`) were detected as A-law, because the wrong-law reading is a perfectly predictable −32 dBFS Nyquist square wave. Detection now prefers the only near-silent interpretation.
- **One uvicorn worker per container.** The job store is process-local, so scale with replicas behind sticky routing, or swap `JobStore` for Redis/S3. Concurrency comes from the event loop (streams) and the process pool (batch).

Main settings (`ATE_*` env vars):
- `MAX_CONCURRENT_JOBS`: batch workers (default cores ÷ 4)
- `BATCH_EXECUTOR`: `process` or `thread`
- `MAX_STREAMS`
- `MAX_UPLOAD_MB`
- `JOB_TTL_S`, `MAX_JOBS`
- `MAX_STREAM_RECORD_S`
- `WARMUP_ENHANCERS`
- `CORS_ORIGINS`
- `ONNX_THREADS`

The container uses about 1.5 GiB RSS with 2 warm batch workers.

## Docker

```bash
docker compose up --build                                # GTCRN + RNNoise + sherpa-onnx, no PyTorch
docker compose build --build-arg WITH_DFN=true           # + DeepFilterNet3 (CPU PyTorch wheels)
```

Models are downloaded and sha256-verified at build time. The image does not yet build the
DeepFilterNet3 ONNX export, so with `WITH_DFN=true` DeepFilterNet3 runs on PyTorch and is
files-only (no live streaming) inside Docker. Containers run as a non-root user
and report health through `/healthz`.
