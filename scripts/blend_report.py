"""Dry/wet blending: does mixing raw audio back in make enhancement help ASR?

    python scripts/asr_benchmark.py --quick --blend 0.25,0.5
    python scripts/blend_report.py --asr base.en

Joins data/asr_bench/<asr>.blend.jsonl (rows ``<enhancer>@<w>``) with the raw and fully-wet
rows of the main run (same deterministic mixes) → benchmarks/blend_<asr>.md (+ .json).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from audio_telemetry.eval.wer import corpus_wer, paired_delta_ci

ROOT = Path(__file__).resolve().parents[1]
ENH = ["gtcrn", "rnnoise", "deepfilternet3"]
SHORT = {"gtcrn": "GTCRN", "rnnoise": "RNNoise", "deepfilternet3": "DFN3"}


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", default="base.en")
    args = ap.parse_args()
    d = ROOT / "data" / "asr_bench"
    blend_rows = _rows(d / f"{args.asr}.blend.jsonl")
    conds = sorted({r["cond"] for r in blend_rows})
    by: dict = defaultdict(dict)  # (cond, front-end) → utt → errors
    words: dict = {}
    for r in _rows(d / f"{args.asr}.jsonl"):
        if r["cond"] in conds:
            name = "none" if r["enhancer"] == "none" else f"{r['enhancer']}@1"
            by[(r["cond"], name)][r["utt"]] = r["errors"]
            words[(r["cond"], r["utt"])] = r["ref_words"]
    for r in blend_rows:
        by[(r["cond"], r["enhancer"])][r["utt"]] = r["errors"]
    weights = sorted({float(r["enhancer"].split("@")[1]) for r in blend_rows}) + [1.0]
    fronts = [f"{e}@{w:g}" for e in ENH for w in weights]

    def order(c: str) -> tuple:
        name, ch = c.split("|")
        noise, _, snr = name.partition("@")
        return (ch != "wb", noise != "clean", noise, -int(snr or 99))

    conds.sort(key=order)
    utts = {c: sorted(set.intersection(*(set(by[(c, f)]) for f in ["none", *fronts])))
            for c in conds}  # fmt: skip

    def arr(c: str, f: str) -> np.ndarray:
        return np.array([by[(c, f)][u] for u in utts[c]])

    def warr(c: str) -> np.ndarray:
        return np.array([words[(c, u)] for u in utts[c]])

    head = " | ".join(f"{SHORT[e]} {w:g}" for e in ENH for w in weights)
    lines = [
        f"# Dry/wet blending — Whisper `{args.asr}`",
        "",
        f"Front-end output = w·enhanced + (1−w)·raw. {len(utts[conds[0]])} utterances × "
        f"{len(conds)} conditions. WER (%); Δ = paired change vs. raw (pp), **bold** = 95 % "
        "CI excludes zero. w = 1 is the plain enhancer from the main benchmark.",
        "",
        f"| Condition | raw | {head} |",
        "|---|---|" + "---|" * len(fronts),
    ]
    summary: dict = {"asr": args.asr, "weights": weights, "conditions": {}, "pooled": {}}
    wins: dict = defaultdict(int)
    losses: dict = defaultdict(int)
    for c in conds:
        base, w_ = arr(c, "none"), warr(c)
        cells, res = [f"{corpus_wer(base, w_) * 100:.1f}"], {"none": corpus_wer(base, w_)}
        for f in fronts:
            err = arr(c, f)
            dl, lo, hi = paired_delta_ci(base, err, w_)
            sig = lo > 0 or hi < 0
            if not c.startswith("clean"):  # these counts sit in the pooled *noisy* table
                wins[f] += sig and dl < 0
                losses[f] += sig and dl > 0
            res[f] = {"wer": corpus_wer(err, w_), "delta": dl, "ci": [lo, hi]}
            t = f"{dl * 100:+.1f}"
            cells.append(f"{'**' + t + '**' if sig else t}")
        summary["conditions"][c] = res
        lines.append(f"| `{c}` | " + " | ".join(cells) + " |")

    noisy = [c for c in conds if not c.startswith("clean")]
    lines += [
        "",
        f"## Pooled over {len(noisy)} noisy conditions",
        "",
        "| Front-end | WER | Δ vs raw (95 % CI) | sig. better / worse |",
        "|---|---|---|---|",
    ]
    base = np.concatenate([arr(c, "none") for c in noisy])
    w_ = np.concatenate([warr(c) for c in noisy])
    lines.append(f"| raw | {corpus_wer(base, w_) * 100:.2f} | – | – |")
    best = None
    for f in fronts:
        err = np.concatenate([arr(c, f) for c in noisy])
        dl, lo, hi = paired_delta_ci(base, err, w_)
        summary["pooled"][f] = {"wer": corpus_wer(err, w_), "delta": dl, "ci": [lo, hi],
                                "sig_better": wins[f], "sig_worse": losses[f]}  # fmt: skip
        if best is None or dl < summary["pooled"][best]["delta"]:
            best = f
        lines.append(
            f"| {SHORT[f.split('@')[0]]} w={f.split('@')[1]} | {corpus_wer(err, w_) * 100:.2f} "
            f"| {dl * 100:+.2f} ({lo * 100:+.2f} … {hi * 100:+.2f}) | "
            f"{wins[f]} / {losses[f]} |"
        )
    summary["best_fixed"] = best

    # per-input oracle over all blends — headroom a router could chase
    oracle = np.concatenate(
        [np.min(np.stack([arr(c, f) for f in ["none", *fronts]]), axis=0) for c in noisy]
    )
    summary["oracle_wer"] = corpus_wer(oracle, w_)
    lines += ["", f"Per-input oracle over raw + all blends: {summary['oracle_wer'] * 100:.2f} %."]

    out = ROOT / "benchmarks"  # (not with_suffix: "base.en" already has a dot)
    (out / f"blend_{args.asr}.md").write_text("\n".join(lines) + "\n")
    (out / f"blend_{args.asr}.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
