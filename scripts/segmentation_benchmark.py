"""Does enhancement help VAD or diarization, even though it hurts ASR?

    python scripts/fetch_eval_data.py
    python scripts/segmentation_benchmark.py --workers 3
    python scripts/segmentation_report.py

Stores model outputs (VAD probabilities, unclipped diarization turns), not scores, in
data/seg_bench/<split>.jsonl, so thresholds and references can be re-scored without
re-running models. ``calib`` (dev-clean) is VAD-only and is used to tune thresholds;
``test`` (test-clean) has no speakers in common with it. Resumable.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import threading
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from audio_telemetry.eval.segmentation import SR, Session, build_sessions

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "seg_bench"
NOISES = ("aircon", "vacuum", "typing", "babble")
ENH = ("gtcrn", "rnnoise", "deepfilternet3")
WETS = (0.25, 1.0)
SPLITS = {"calib": ("dev-clean", 18, 1), "test": ("test-clean", 30, 0)}  # subset, n, seed


def conditions() -> list[dict]:
    out = [{"id": "clean|wb", "noise": None, "snr": None, "channel": "wb"}]
    for noise in NOISES:
        for snr in (10, 5, 0):
            out.append({"id": f"{noise}@{snr}|wb", "noise": noise, "snr": snr, "channel": "wb"})
    out.append({"id": "clean|tel", "noise": None, "snr": None, "channel": "tel"})
    for noise in NOISES:
        out.append({"id": f"{noise}@10|tel", "noise": noise, "snr": 10, "channel": "tel"})
    return out


def degrade(session: Session, cond: dict):  # noqa: ANN201
    from audio_telemetry.core.audio import AudioSignal
    from audio_telemetry.eval import mixing

    x = session.audio
    if cond["noise"]:
        seed = zlib.crc32(f"{session.id}|{cond['id']}".encode())
        x = mixing.mix(x, mixing.noise_segment(cond["noise"], x.size, seed), cond["snr"])
    return mixing.telephony(x) if cond["channel"] == "tel" else AudioSignal(x, SR)


def front_ends(native):  # noqa: ANN001, ANN201
    """``(name, 16 kHz signal)`` as EnhanceStage hands it to VAD and diarization."""
    from audio_telemetry.core.audio import AudioSignal
    from audio_telemetry.processors.enhancer import blend, run_enhancer

    yield "none", native.standardize(SR)
    for name in ENH:
        wet, _ = run_enhancer(name, native)
        dry = native.standardize(wet.sample_rate).samples
        for w in WETS:
            yield (
                f"{name}@{w:g}",
                AudioSignal(blend(wet.samples, dry, w), wet.sample_rate).standardize(SR),
            )


def _init() -> None:
    import torch

    torch.set_num_threads(1)
    threading.Thread(target=_exit_with_parent, args=(os.getppid(),), daemon=True).start()


def _exit_with_parent(parent: int) -> None:
    """Pool workers otherwise outlive a killed parent indefinitely, holding their memory."""
    while os.getppid() == parent:
        time.sleep(2)
    os._exit(1)


def run_unit(session: Session, cond: dict, diarize: bool) -> list[dict]:
    from audio_telemetry.processors.diarization import get_diarizer
    from audio_telemetry.processors.vad import SileroVADStream

    rows = []
    for name, sig in front_ends(degrade(session, cond)):
        probs = SileroVADStream(SR).push(sig.samples)
        packed = np.round(probs.astype(np.float64) * 65535).astype("<u2").tobytes()
        row = {"session": session.id, "cond": cond["id"], "front": name,
               "duration_s": sig.duration_s,
               "probs": base64.b64encode(packed).decode()}  # fmt: skip
        if diarize:
            d = get_diarizer("sherpa-onnx")  # never the silent single-speaker fallback
            for key, k in (("known", len(session.speakers)), ("auto", None)):
                turns = d.diarize(sig, k).turns
                row[key] = [[t.start_s, t.end_s, t.speaker] for t in turns]
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--split", choices=[*SPLITS, "all"], default="all")
    ap.add_argument("--limit", type=int, help="first N sessions only (pilot; resumable)")
    args = ap.parse_args()

    os.environ["ATE_ONNX_THREADS"] = "1"  # inherited by the spawned workers
    os.environ["OMP_NUM_THREADS"] = "1"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    conds = conditions()
    for split in SPLITS if args.split == "all" else [args.split]:
        subset, n, seed = SPLITS[split]
        sessions = build_sessions(subset, n, seed=seed)[: args.limit]
        out = OUT_DIR / f"{split}.jsonl"
        done = set()
        if out.exists():
            done = {(r["session"], r["cond"]) for r in map(json.loads, out.open())}
        units = [(s, c) for s in sessions for c in conds if (s.id, c["id"]) not in done]
        print(f"{split}: {len(units)}/{len(sessions) * len(conds)} units to run", flush=True)
        if not units:
            continue
        t0 = time.perf_counter()
        ctx = get_context("spawn")
        with (
            out.open("a") as fh,
            ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_init) as pool,
        ):
            futs = [pool.submit(run_unit, s, c, split == "test") for s, c in units]
            for i, fut in enumerate(as_completed(futs), 1):
                fh.write("".join(json.dumps(r) + "\n" for r in fut.result()))
                fh.flush()
                if i % 12 == 0 or i == len(futs):
                    el = (time.perf_counter() - t0) / 60
                    print(f"  {i}/{len(futs)} units · {el:.1f} min elapsed · "
                          f"ETA {el / i * (len(futs) - i):.1f} min", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
