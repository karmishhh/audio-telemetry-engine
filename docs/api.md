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

## Monitor external audio over HTTP

Open **Monitor** in Studio. To publish a file at playback speed from a terminal:

```sh
ffmpeg -re -i input.wav -ac 1 -ar 16000 -f s16be - | \
  curl -X POST -T - -H 'Content-Type: audio/L16; rate=16000' \
  'http://127.0.0.1:8000/v1/ingest?source=demo&track=voice'
```

Use one POST per track. The body is headerless, signed **big-endian** 16-bit
PCM ([audio/L16, RFC 4856 §2.1.15](https://www.rfc-editor.org/rfc/rfc4856#section-2.1.15)).
Set `rate` to 8000, 11025, 16000, 22050, 24000, 32000, 44100 or 48000 Hz.
Only mono is supported. Omit `channels` or set it to 1. An HTTP client can
stream with chunked transfer encoding. Disable request and response buffering
on reverse proxies. Content type errors return 415, empty uploads and incomplete
final samples return 400, and a full server returns 503. Uploads share
`ATE_MAX_STREAMS` with the WebSocket service.

- Optional query parameters `source` and `track` identify a set of tracks and
  a signal within it (defaults `external` and `audio`, 1–64 ASCII letters, digits,
  underscores, dots or hyphens). Use opaque labels. Each upload has its own
  `session_id`, even when labels coincide.
- Time advances with received samples. To represent a gap or a rate change,
  start a new upload with `offset_ms` set to its start on the source timeline
  (default 0). Transport arrival times do not determine audio time.
- `GET /v1/monitor` sends server-sent events. Each JSON array replaces the previous
  list of active tracks. Entries start with the labels, session ID, sample rate and
  offset. Every 200 ms of audio they acquire `t_s` (seconds since upload start),
  `input` levels, cumulative `clipped_samples`, a `mel` spectrogram and `vad`
  when Silero is installed. The feed includes recent speech boundaries in
  `events`, enhancer settings, and `latency` with processing costs per stage.
  Slow readers skip snapshots. A track disappears when its request ends.
  A successful POST returns the identifiers, rate, offset, duration in seconds
  and total clipped samples, including the final partial window.

### Read the live display

![Monitor showing overlapping speech on two synthetic tracks, with GTCRN on the caller and RNNoise on the agent](images/monitor.png)

Group related tracks under one source and keep them on a common clock. Include
silence on idle tracks. Monitor aligns the last 20 seconds of detected speech
using audio time and `offset_ms`. **Last gap** is the latest pause between
different tracks. **Overlap** counts time with speech on two or more tracks.
Both depend on VAD and on how accurately the publisher has aligned the streams.
They cannot isolate model, network or playback latency. **No data** means the
track has gone two seconds without a new audio window. **Freeze view** pauses
the local display while processing continues.

Use the comparison control on a track, or send
`PUT /v1/monitor/{session_id}/comparison` with a JSON body such as
`{"enhancer":"gtcrn","enhancer_mix":0.25}`. Choose an available streaming
enhancer from `/v1/capabilities` or `none`. The mix is in (0, 1] and defaults
to 1. A 202 response queues the change for the next full audio window. The last
pending setting wins. The feed shows the applied settings, `output` levels and
`mel_out` during enhancement, or an `error` if the switch failed. VAD runs on
the comparison signal. Settings affect everyone viewing this track and its
optional report. Neither endpoint sends audio back to the publisher.

### Inspect levels and revisit a completed call

Click a speech lane, **Last gap**, **Overlap** or **Clipped in view** to freeze
a point on the shared clock. Step by 200 ms using the arrow keys or the buttons.
Hatching marks periods with no level measurements in this browser. The live
view gives a trailing track two seconds to catch up before marking its
unmeasured tail. Freezing the view shows all missing measurements immediately.
Voice activity events can still be visible there. **Resume** returns to the live source.

Session history is off by default. To enable it on a trusted server, set
`ATE_MONITOR_HISTORY_S=3600` before startup. For each call the server keeps
numeric levels, clipping counts, voice activity events, processing times and
enhancer settings in memory. It stores no audio, spectrograms or transcripts
in the history. Collection works with the browser closed. Anyone with server
access can view, export and delete these measurements. Use opaque labels.

Give each simultaneous call its own `source`. Once its last track disconnects,
**Session history → Review** opens the aligned tracks and an event list.
Select an event to inspect the levels around it. **Export JSON** saves a copy
that **Open JSON** reads locally in the browser. Treat exported files as
sensitive. Deleting a session does not remove exports or separate recordings.

![Review of a completed synthetic call with 207 clipped samples on the caller track at 1.7 seconds](images/monitor-review.png)

- `GET /v1/monitor/sessions` lists completed sessions and the configured limits.
- `GET /v1/monitor/sessions/{id}` returns the measurements used by Review.
- `DELETE /v1/monitor/sessions/{id}` removes the session for all viewers.

The history covers complete 200 ms windows up to the configured audio time
(maximum one hour), with a limit of 64 tracks and 36,000 measurements per call.
That covers one hour for two simultaneous tracks. The server labels partial
sessions. Completed sessions expire after `ATE_JOB_TTL_S` (default 30 minutes),
on server restart, or earlier when the oldest entries are evicted to stay under
`ATE_MAX_JOBS` sessions and 72,000 total measurements.

### Opt into a shared recording

`POST /v1/ingest` never records. Viewers cannot turn on recording.
To share audio for analysis, the **publisher** explicitly uses
`POST /v1/ingest/record` with the same format and labels. This enables the
REC indicator. Optional query parameters `dnsmos`, `diarization` and
`profiling` default to true. The server accepts a completed upload with
HTTP 202 and runs analysis in the background, holding a stream slot until
it finishes. Interrupted uploads are discarded.

- Recording covers the first `ATE_MAX_STREAM_RECORD_S` seconds (default 300).
  Monitoring continues at the limit. A zero limit disables recorded uploads.
- `GET /v1/monitor/reports` lists processing and available Monitor reports.
  Only explicit Monitor recordings are listed. Use the existing
  `/v1/jobs/{job_id}` routes to view, listen, export or delete a recording.
  Reports use the same in-memory job limits and expiry as Live, by default
  50 jobs and 30 minutes from creation.
- **Everyone with access to the server can observe and change comparisons,
  and download or delete shared recordings.** Use a trusted local service
  or protect all routes with authenticated HTTPS. Only send audio you have
  permission to share. Use one server process for publishers and observers.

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
