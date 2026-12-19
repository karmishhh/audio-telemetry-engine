"""How many speakers? Tuning the estimated-count clustering (sherpa-onnx + merge pass).

    python scripts/threshold_sweep.py run --set calib            # synthetic, dev-clean
    python scripts/threshold_sweep.py run --set test             # synthetic, test-clean
    python scripts/threshold_sweep.py run --set ami --thresholds 0.9 1.0 1.1
    python scripts/threshold_sweep.py embed --set ami --threshold 0.9
    python scripts/threshold_sweep.py report > benchmarks/speaker_count.md

``run`` stores first-pass turns (no merge) per threshold in data/threshold_sweep.jsonl.
``embed`` caches one voice embedding per turn piece of those runs, so the merge pass can be
re-scored for any setting in seconds. Raw (un-enhanced) audio only. ``calib`` (LibriSpeech
dev-clean) and AMI with one meeting series held out are the tuning sets; ``test`` is held
out. AMI rows at the old 0.6 threshold come from data/ami/bench.jsonl (front ``none``).
Resumable. Results: README, "Estimating the speaker count".
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from segmentation_benchmark import SPLITS, _init, conditions, degrade

from audio_telemetry.eval import ami
from audio_telemetry.eval import segmentation as seg
from audio_telemetry.processors.diarization import merge_clusters, turn_pieces
from audio_telemetry.schemas import SpeakerTurn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "threshold_sweep.jsonl"
EMB = ROOT / "data" / "threshold_sweep_emb"
SYNTH_THRESHOLDS = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2)
CONDS = ("clean|wb", "aircon@5|wb", "vacuum@5|wb", "typing@5|wb", "babble@5|wb", "clean|tel")
SIMS = (0.6, 0.65, 0.7, 0.75, 0.8, 0.85)
SHARES = (0.0, 0.01, 0.02)
CHOSEN = (0.9, 0.75, 0.02)  # threshold, merge similarity, min cluster share (the defaults)


def sessions(split: str) -> list:
    subset, n, seed = SPLITS[split]
    return seg.build_sessions(subset, n, seed=seed)


def as_rows(turns: list) -> list:
    return [[t.start_s, t.end_s, t.speaker] for t in turns]


def run_synth(session, cond: dict, split: str, thresholds: list[float]) -> list[dict]:  # noqa: ANN001
    from audio_telemetry.processors.diarization import get_diarizer

    sig = degrade(session, cond).standardize(seg.SR)
    d = get_diarizer("sherpa-onnx")
    return [
        {"set": split, "unit": session.id, "cond": cond["id"], "threshold": t,
         "turns": as_rows(d.diarize(sig, None, threshold=t, merge=False).turns)}
        for t in thresholds
    ]  # fmt: skip


def run_ami(meeting: ami.Meeting, threshold: float) -> list[dict]:
    from audio_telemetry.core.audio import AudioSignal
    from audio_telemetry.processors.diarization import get_diarizer

    sig = AudioSignal(ami.load_audio(meeting.id), ami.SR)
    d = get_diarizer("sherpa-onnx")
    turns = d.diarize(sig, None, threshold=threshold, merge=False).turns
    return [{"set": "ami", "unit": meeting.id, "cond": "sdm", "threshold": threshold,
             "turns": as_rows(turns)}]  # fmt: skip


def load_runs(name: str, thr: float) -> dict:
    """``(unit, cond) → first-pass turns``."""
    if name == "ami" and thr == 0.6:
        bench = map(json.loads, (ROOT / "data" / "ami" / "bench_before_merge.jsonl").open())
        return {(r["meeting"], "sdm"): r["auto"] for r in bench if r["front"] == "none"}
    rows = map(json.loads, OUT.open()) if OUT.exists() else []
    return {(r["unit"], r["cond"]): r["turns"] for r in rows
            if r["set"] == name and r["threshold"] == thr}  # fmt: skip


def run(args: argparse.Namespace) -> None:
    os.environ["ATE_ONNX_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    rows = map(json.loads, OUT.open()) if OUT.exists() else []
    done = {(r["set"], r["unit"], r["cond"], r["threshold"]) for r in rows}
    jobs = []
    if args.set == "ami":
        for m in sorted(ami.meetings(), key=lambda m: -m.uem[1]):
            jobs += [
                (run_ami, (m, t)) for t in args.thresholds if ("ami", m.id, "sdm", t) not in done
            ]
    else:
        thresholds = args.thresholds or list(SYNTH_THRESHOLDS)
        for s in sessions(args.set):
            for c in [c for c in conditions() if c["id"] in CONDS]:
                todo = [t for t in thresholds if (args.set, s.id, c["id"], t) not in done]
                if todo:
                    jobs.append((run_synth, (s, c, args.set, todo)))
    print(f"{len(jobs)} units to run", flush=True)
    if not jobs:
        return
    with (
        OUT.open("a") as fh,
        ProcessPoolExecutor(
            args.workers, mp_context=get_context("spawn"), initializer=_init
        ) as pool,
    ):
        futs = [pool.submit(fn, *a) for fn, a in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            fh.writelines(json.dumps(row) + "\n" for row in fut.result())
            fh.flush()
            if i % 20 == 0 or i == len(futs) or args.set == "ami":
                print(f"  {i}/{len(futs)}", flush=True)


def embed(args: argparse.Namespace) -> None:
    from audio_telemetry.processors.diarization import get_diarizer

    d = get_diarizer("sherpa-onnx")
    conds = {c["id"]: c for c in conditions()}
    synth = {} if args.set == "ami" else {s.id: s for s in sessions(args.set)}
    out = {}
    for (unit, cond), turns in load_runs(args.set, args.threshold).items():
        if args.set == "ami":
            x = ami.load_audio(unit)
        else:
            x = degrade(synth[unit], conds[cond]).standardize(seg.SR).samples
        out[unit, cond] = [(k, e - s, d._embed(x[int(s * seg.SR) : int(e * seg.SR)]))
                           for k, s, e in turn_pieces(turns)]  # fmt: skip
    EMB.mkdir(exist_ok=True)
    with (EMB / f"{args.set}_{args.threshold:g}.pkl").open("wb") as fh:
        pickle.dump(out, fh)


def references(name: str):  # noqa: ANN201
    """``unit → (speaker × frame reference, scored frames, true speaker count)``."""
    if name == "ami":
        out = {}
        for m in ami.meetings():
            n = m.n_frames(m.uem[1])
            out[m.id] = (m.reference(n), m.diar_scored(n, 0.0), len(m.speakers))
        return out
    return {s.id: (*s.diar_reference(), len(s.speakers)) for s in sessions(name)}


def score(name: str, thr: float, refs: dict, merge: tuple[float, float] | None) -> dict:
    """``unit → [der counts…, estimated − true count]`` summed over that unit's conditions."""
    runs = load_runs(name, thr)
    emb = None
    if merge:
        path = EMB / f"{name}_{thr:g}.pkl"
        if not path.exists():
            return {}
        with path.open("rb") as fh:
            emb = pickle.load(fh)
    per: dict = defaultdict(list)
    for key, turns in runs.items():
        mp = merge_clusters(emb[key], *merge) if emb is not None else {}
        hyp = [SpeakerTurn(start_s=a, end_s=b, speaker=mp.get(k, k)) for a, b, k in turns]
        ref, scored, n_spk = refs[key[0]]
        per[key[0]].append(
            (seg.der_counts(hyp, ref, scored), len({t.speaker for t in hyp}) - n_spk)
        )
    return per


def summary(per: dict, keep=lambda unit: True) -> tuple[float, float, float]:  # noqa: ANN001
    items = [i for u, v in per.items() if keep(u) for i in v]
    c = np.sum([i[0] for i in items], axis=0)
    err = np.array([i[1] for i in items])
    return c[:3].sum() / c[3], float((err == 0).mean()), float(err.mean())


def series_cv(grid: dict) -> list[tuple[str, tuple, float]]:
    """Leave one AMI meeting series out: choose the setting on the other three."""
    out = []
    for series in sorted({u[:6] for per in grid.values() for u in per}):
        best = min(grid, key=lambda g: summary(grid[g], lambda u, s=series: u[:6] != s)[0])
        out.append((series, best, summary(grid[best], lambda u, s=series: u[:6] == s)[0]))
    return out


def report(_: argparse.Namespace) -> None:
    print("# Estimating the speaker count\n\nDER (no collar, overlap scored) and estimated − "
          "true speaker count, raw audio, speaker count not given. Synthetic sets: 6 "
          "conditions per session (clean, 4 noises at 5 dB, telephone). Merge pass = merge "
          "similarity / min cluster share. Shipped: threshold 0.9, merge 0.75 / 0.02. "
          "Generated by `scripts/threshold_sweep.py report`.")  # fmt: skip
    head = "| first-pass threshold | merge pass | DER % | exact count | count bias | units |"
    for name in ("calib", "test", "ami"):
        thresholds = sorted({float(t) for t in SYNTH_THRESHOLDS} | {0.6, 0.9, 1.0, 1.1})
        runs = [t for t in thresholds if load_runs(name, t)]
        if not runs:
            continue
        refs = references(name)
        print(f"\n## {name}\n\n{head}\n|---|---|---|---|---|---|")
        for t in runs:
            for merge in (None, CHOSEN[1:]):
                per = score(name, t, refs, merge)
                if per:
                    d, exact, bias = summary(per)
                    tag = f"{merge[0]:g} / {merge[1]:g}" if merge else "off"
                    print(f"| {t:g} | {tag} | {d * 100:.1f} | {exact * 100:.0f} % | "
                          f"{bias:+.2f} | {sum(map(len, per.values()))} |")  # fmt: skip
        if name == "ami":
            grid = {}
            for t in runs:
                grid[t, 99.0, 0.0] = score(name, t, refs, None)
                for sim in SIMS:
                    for share in SHARES:
                        per = score(name, t, refs, (sim, share))
                        if per:
                            grid[t, sim, share] = per
            print("\n## AMI, leave one meeting series out\n")
            print("Setting = (first-pass threshold, merge similarity, min cluster share); "
                  "99 = merge off.\n\n| held-out series | chosen on the other 3 | DER % |\n"
                  "|---|---|---|")  # fmt: skip
            for series, best, d in series_cv(grid):
                print(f"| {series} | {best} | {d * 100:.1f} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--set", choices=("calib", "test", "ami"), required=True)
    r.add_argument("--thresholds", type=float, nargs="*")
    r.add_argument("--workers", type=int, default=3)
    e = sub.add_parser("embed")
    e.add_argument("--set", choices=("calib", "test", "ami"), required=True)
    e.add_argument("--threshold", type=float, required=True)
    sub.add_parser("report")
    args = ap.parse_args()
    {"run": run, "embed": embed, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
