"""Stream an audio file to ``/v1/stream`` in real time, like a microphone would.

    python scripts/stream_client.py tests/data/noisy_snr0.wav --enhancer rnnoise -o enhanced.wav
    python scripts/stream_client.py call.ulaw --encoding pcm_mulaw --rate 8000 --streams 4

Measures per-chunk round-trip time (send → enhanced audio back) under real-time pacing,
reports end-to-end latency (algorithmic + buffered + RTT) and the server's live telemetry.
"""

from __future__ import annotations

import argparse
import asyncio
import bisect
import json
import statistics
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import websockets

from audio_telemetry.processors.codec import ingest
from audio_telemetry.stream import decode_payload, encode_payload


async def run_stream(url: str, x: np.ndarray, args: argparse.Namespace, idx: int) -> dict:
    chunk = int(args.rate * args.chunk_ms / 1000)
    sent_at: list[float] = []
    rtts: list[float] = []
    out: list[np.ndarray] = []
    telemetry: list[dict] = []
    vad_events: list[dict] = []
    summary: dict = {}
    stopped = False
    async with websockets.connect(url, max_size=None) as ws:
        start = {"type": "start", "sample_rate": args.rate, "encoding": args.encoding,
                 "enhancer": args.enhancer}  # fmt: skip
        await ws.send(json.dumps(start))
        ready = json.loads(await ws.recv())
        if ready.get("type") != "ready":
            raise SystemExit(f"stream {idx}: {ready}")

        async def sender() -> None:
            t0 = time.perf_counter()
            for n, i in enumerate(range(0, x.size, chunk)):
                # real-time pacing: chunk n is "captured" at t0 + n*chunk_ms
                await asyncio.sleep(max(0.0, t0 + n * args.chunk_ms / 1000 - time.perf_counter()))
                sent_at.append(time.perf_counter())
                await ws.send(encode_payload(x[i : i + chunk], args.encoding))
            nonlocal stopped
            await asyncio.sleep(0.2)  # let in-flight replies land before the flush
            stopped = True
            await ws.send(json.dumps({"type": "stop"}))

        async def receiver() -> None:
            nonlocal summary
            async for msg in ws:
                if isinstance(msg, bytes):
                    # The server answers chunk-by-chunk and in order, so a reply belongs to
                    # the most recent chunk sent before it arrived (valid while RTT < chunk
                    # interval; buffering inside the enhancer is reported separately).
                    now = time.perf_counter()
                    j = bisect.bisect_right(sent_at, now) - 1
                    if j >= 0 and not stopped:
                        rtts.append((now - sent_at[j]) * 1000)
                    out.append(decode_payload(msg, args.encoding))
                    continue
                m = json.loads(msg)
                if m["type"] == "telemetry":
                    telemetry.append(m)
                elif m["type"] == "vad":
                    vad_events.append(m)
                elif m["type"] == "summary":
                    summary = m
                elif m["type"] == "error":
                    raise SystemExit(f"stream {idx}: {m['message']}")

        await asyncio.gather(sender(), receiver())
    buffered = statistics.median(t["latency"]["buffered_ms"] for t in telemetry) if telemetry else 0
    return {
        "idx": idx, "ready": ready, "summary": summary, "telemetry": telemetry,
        "vad_events": vad_events, "audio": np.concatenate(out) if out else np.zeros(0),
        "rtt_p50": statistics.median(rtts) if rtts else float("nan"),
        "rtt_p95": float(np.percentile(rtts, 95)) if rtts else float("nan"),
        "buffered_ms": buffered,
    }  # fmt: skip


async def main_async(args: argparse.Namespace) -> None:
    sig = ingest(args.path.read_bytes(), args.path.name).native.standardize(args.rate)
    x = sig.samples[: int(args.seconds * args.rate)] if args.seconds else sig.samples
    url = f"{args.url.rstrip('/')}/v1/stream"
    t0 = time.perf_counter()
    results = await asyncio.gather(*(run_stream(url, x, args, i) for i in range(args.streams)))
    wall = time.perf_counter() - t0
    audio_s = x.size / args.rate
    print(f"\n{args.streams} stream(s) × {audio_s:.1f}s of audio, wall {wall:.1f}s "
          f"(real-time pacing ⇒ ≥ {audio_s:.1f}s)")  # fmt: skip
    for r in results:
        s, alg = r["summary"], r["ready"]["algorithmic_latency_ms"]
        e2e = alg + r["buffered_ms"] + r["rtt_p50"]
        print(f"  stream {r['idx']}: {r['ready']['enhancer']:8s} server RTF {s.get('rtf')}  "
              f"RTT p50 {r['rtt_p50']:.1f} ms / p95 {r['rtt_p95']:.1f} ms  "
              f"→ end-to-end ≈ {e2e:.0f} ms (alg {alg:.0f} + buf {r['buffered_ms']:.0f} + RTT)  "
              f"vad events {len(r['vad_events'])}  job {s.get('job_id')}")  # fmt: skip
    r0 = results[0]
    if r0["telemetry"]:
        t = r0["telemetry"][len(r0["telemetry"]) // 2]
        print("  mid-stream telemetry:", json.dumps({k: t[k] for k in ("input", "output",
              "latency")}))  # fmt: skip
    if "quality_delta" in r0["summary"]:
        print("  session quality delta:", r0["summary"]["quality_delta"])
    if args.output:
        sf.write(args.output, r0["audio"], args.rate)
        print(f"  wrote {args.output}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--url", default="ws://127.0.0.1:8000")
    ap.add_argument(
        "--enhancer", default="rnnoise", choices=["none", "gtcrn", "rnnoise", "deepfilternet3"]
    )
    ap.add_argument("--encoding", default="pcm_s16le",
                    choices=["pcm_s16le", "pcm_f32le", "pcm_mulaw", "pcm_alaw"])  # fmt: skip
    ap.add_argument("--rate", type=int, default=48_000)
    ap.add_argument("--chunk-ms", type=float, default=20.0)
    ap.add_argument("--seconds", type=float, default=0.0, help="truncate input")
    ap.add_argument("--streams", type=int, default=1, help="concurrent sessions")
    ap.add_argument("-o", "--output", type=Path)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
