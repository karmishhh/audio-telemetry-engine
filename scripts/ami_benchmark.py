"""The VAD / diarization benchmark on real meetings: AMI test set, single distant mic.

    python scripts/ami_benchmark.py --prepare        # parquet → data/ami/audio/*.flac, once
    python scripts/ami_benchmark.py --workers 2
    python scripts/ami_report.py
    python scripts/ami_benchmark.py --redo-auto      # re-run only the estimated-count turns

Needs data/ami/{parquet,rttm,uem} (see README). Stores model outputs, not scores, in
data/ami/bench.jsonl, one row per (meeting, front-end). Resumable.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np

from audio_telemetry.eval import ami

OUT = ami.AMI / "bench.jsonl"
FRONTS = ("none", "rnnoise@0.25", "rnnoise@1", "deepfilternet3@1")
CHUNK_S, OVERLAP_S = 120.0, 2.0  # whole-meeting DFN3 at 48 kHz would not fit in 8 GB


def enhance_long(name: str, x: np.ndarray, mix: float) -> np.ndarray:
    """Offline enhancement in overlapping chunks, cross-faded, back at 16 kHz."""
    from audio_telemetry.core.audio import AudioSignal
    from audio_telemetry.processors.enhancer import run_enhancer

    sr = ami.SR
    step, ov = int(CHUNK_S * sr), int(OVERLAP_S * sr)
    out = np.zeros_like(x)
    weight = np.zeros_like(x)
    for start in range(0, x.size, step):
        a, b = max(0, start - ov), min(x.size, start + step + ov)
        wet, _ = run_enhancer(name, AudioSignal(x[a:b], sr), mix)
        y = wet.standardize(sr).samples[: b - a]
        w = np.ones(y.size, np.float32)
        ramp = np.linspace(0, 1, ov, dtype=np.float32)
        if a > 0:
            w[:ov] = ramp  # every chunk after the first is at least ov long
        if b < x.size:
            w[-ov:] = ramp[::-1]
        out[a : a + y.size] += y * w
        weight[a : a + y.size] += w
    return out / np.maximum(weight, 1e-6)


def _init() -> None:
    import torch

    torch.set_num_threads(1)
    threading.Thread(target=_exit_with_parent, args=(os.getppid(),), daemon=True).start()


def _exit_with_parent(parent: int) -> None:
    """Pool workers otherwise outlive a killed parent indefinitely, holding their memory."""
    while os.getppid() == parent:
        time.sleep(2)
    os._exit(1)


def run_unit(meeting: ami.Meeting, front: str) -> dict:
    from audio_telemetry.core.audio import AudioSignal
    from audio_telemetry.processors.diarization import get_diarizer
    from audio_telemetry.processors.vad import SileroVADStream

    x = ami.load_audio(meeting.id)
    t0 = time.perf_counter()
    name, _, w = front.partition("@")
    if name != "none":
        x = enhance_long(name, x, float(w))
    t1 = time.perf_counter()
    probs = SileroVADStream(ami.SR).push(x)
    packed = np.round(probs.astype(np.float64) * 65535).astype("<u2").tobytes()
    sig = AudioSignal(x, ami.SR)
    d = get_diarizer("sherpa-onnx")  # never the silent single-speaker fallback
    row = {"meeting": meeting.id, "front": front, "duration_s": sig.duration_s,
           "probs": base64.b64encode(packed).decode(), "enhance_s": round(t1 - t0, 1)}  # fmt: skip
    for key, k in (("known", len(meeting.speakers)), ("auto", None)):
        row[key] = [[t.start_s, t.end_s, t.speaker] for t in d.diarize(sig, k).turns]
    row["total_s"] = round(time.perf_counter() - t0, 1)
    return row


def redo_auto(meeting: ami.Meeting, front: str) -> tuple[str, str, list]:
    """Estimated-count turns only, with the current clustering settings."""
    from audio_telemetry.core.audio import AudioSignal
    from audio_telemetry.processors.diarization import get_diarizer

    x = ami.load_audio(meeting.id)
    name, _, w = front.partition("@")
    if name != "none":
        x = enhance_long(name, x, float(w))
    turns = get_diarizer("sherpa-onnx").diarize(AudioSignal(x, ami.SR), None).turns
    return meeting.id, front, [[t.start_s, t.end_s, t.speaker] for t in turns]


def run_redo_auto(meetings: list[ami.Meeting], workers: int) -> None:
    """Rewrites ``auto`` in place; progress goes to ``bench.auto.jsonl`` so it resumes."""
    part = OUT.with_suffix(".auto.jsonl")
    fresh = {}
    if part.exists():
        fresh = {(r[0], r[1]): r[2] for r in map(json.loads, part.open())}
    units = [(m, f) for m in sorted(meetings, key=lambda m: -m.uem[1]) for f in FRONTS
             if (m.id, f) not in fresh]  # fmt: skip
    print(f"{len(units)}/{len(meetings) * len(FRONTS)} units to run", flush=True)
    with (
        part.open("a") as fh,
        ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init) as pool,
    ):
        futs = [pool.submit(redo_auto, m, f) for m, f in units]
        for i, fut in enumerate(as_completed(futs), 1):
            mid, front, turns = fut.result()
            fresh[mid, front] = turns
            fh.write(json.dumps([mid, front, turns]) + "\n")
            fh.flush()
            print(f"  {i}/{len(futs)} {mid} {front}", flush=True)
    rows = [json.loads(line) for line in OUT.open()]
    for r in rows:
        r["auto"] = fresh.get((r["meeting"], r["front"]), r["auto"])
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    part.unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="unpack parquet to FLAC and exit")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", nargs="*", help="meeting ids (pilot; resumable)")
    ap.add_argument("--redo-auto", action="store_true", help="re-run estimated-count turns")
    args = ap.parse_args()
    if args.prepare:
        for p in ami.prepare():
            print("wrote", p.name, flush=True)
        return

    os.environ["ATE_ONNX_THREADS"] = "1"  # inherited by the spawned workers
    os.environ["OMP_NUM_THREADS"] = "1"
    meetings = [m for m in ami.meetings() if not args.only or m.id in args.only]
    if args.redo_auto:
        run_redo_auto(meetings, args.workers)
        return
    done = set()
    if OUT.exists():
        done = {(r["meeting"], r["front"]) for r in map(json.loads, OUT.open())}
    longest = sorted(meetings, key=lambda m: -m.uem[1])  # big units first: better packing
    units = [(m, f) for m in longest for f in FRONTS if (m.id, f) not in done]
    print(f"{len(units)}/{len(meetings) * len(FRONTS)} units to run", flush=True)
    if not units:
        return
    t0 = time.perf_counter()
    with (
        OUT.open("a") as fh,
        ProcessPoolExecutor(
            args.workers, mp_context=get_context("spawn"), initializer=_init
        ) as pool,
    ):
        futs = {pool.submit(run_unit, m, f): (m, f) for m, f in units}
        for i, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            el = (time.perf_counter() - t0) / 60
            took = row["total_s"] / 60
            print(f"  {i}/{len(futs)} {row['meeting']} {row['front']} ({took:.1f} min) · "
                  f"{el:.1f} min elapsed", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
