"""VAD / diarization benchmark → benchmarks/segmentation.md (+ .json).

    python scripts/segmentation_report.py
    python scripts/segmentation_report.py --partial   # preview of an unfinished run (stdout only)

* VAD is judged at the shipped threshold, at a per-front-end threshold tuned on the calib
  split, and threshold-free (AUC), so a shifted operating point can't pass for a better model.
* Diarization is scored as the pipeline runs it (both stages on the front-end's signal),
  with enhancement for VAD only (diarizer on raw audio), and without VAD clipping.
* CIs resample whole sessions: one session's 16 noisy conditions are not independent.
"""

from __future__ import annotations

import argparse
import base64
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from segmentation_benchmark import ENH, SPLITS, WETS, conditions

from audio_telemetry.eval import segmentation as seg
from audio_telemetry.processors.vad import VADParams, probabilities_to_segments
from audio_telemetry.schemas import SpeakerTurn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "seg_bench"
FRONTS = ["none", *(f"{e}@{w:g}" for e in ENH for w in WETS)]
SHORT = {"none": "raw", "gtcrn": "GTCRN", "rnnoise": "RNNoise", "deepfilternet3": "DFN3"}
VAD_HOP = 512 / seg.SR
GRID = [round(float(t), 2) for t in np.arange(0.05, 0.96, 0.05)]
DEFAULT = VADParams().threshold
RANGES = (30.0, 35.0, 40.0)  # reference sensitivity; 35 dB is the headline
COMPARISONS = len(FRONTS) - 1


def label(front: str) -> str:
    name, _, w = front.partition("@")
    return SHORT[name] + (f" {float(w) * 100:.0f}%" if w else "")


def load(split: str, partial: bool) -> tuple[list[seg.Session], list[str], dict]:
    subset, n, seed = SPLITS[split]
    conds = [c["id"] for c in conditions()]
    rows = {}
    for r in map(json.loads, (DATA / f"{split}.jsonl").open()):
        rows[r["session"], r["cond"], r["front"]] = r
    every = seg.build_sessions(subset, n, seed=seed)
    if partial:
        conds = [c for c in conds if any((s.id, c, "none") in rows for s in every)]
    sessions = [s for s in every if all((s.id, c, f) in rows for c in conds for f in FRONTS)]
    if not sessions or (len(sessions) < n and not partial):
        raise SystemExit(f"{split}: {len(sessions)}/{n} sessions complete (try --partial)")
    return sessions, conds, rows


def segments(row: dict, threshold: float) -> list:
    p = np.frombuffer(base64.b64decode(row["probs"]), "<u2") / 65535
    return probabilities_to_segments(p, VAD_HOP, row["duration_s"], VADParams(threshold=threshold))


def frame_probs(row: dict, n: int) -> np.ndarray:
    p = np.frombuffer(base64.b64decode(row["probs"]), "<u2") / 65535
    at = ((np.arange(n) + 0.5) * seg.HOP_S / VAD_HOP).astype(int)
    return p[np.minimum(at, p.size - 1)]


def balanced_error(c: np.ndarray) -> np.ndarray:
    return (c[..., 0] / np.maximum(c[..., 1], 1) + c[..., 2] / np.maximum(c[..., 3], 1)) / 2


def der(c: np.ndarray) -> np.ndarray:
    return c[..., :3].sum(axis=-1) / np.maximum(c[..., 3], 1)


def mean_auc(c: np.ndarray) -> np.ndarray:
    return c[..., 0] / c[..., 1]


def tune(partial: bool) -> dict[str, float]:
    """One threshold per front-end (as a deployment would set it): lowest pooled balanced
    error over the noisy calib conditions."""
    sessions, conds, rows = load("calib", partial)
    noisy = [c for c in conds if not c.startswith("clean")]
    total = np.zeros((len(FRONTS), len(GRID), 4))
    for s in sessions:
        speech, scored, _ = s.vad_reference()
        for c in noisy:
            for i, f in enumerate(FRONTS):
                for j, t in enumerate(GRID):
                    hyp = seg.segments_to_mask(segments(rows[s.id, c, f], t), s.n_frames)
                    total[i, j] += seg.vad_counts(hyp, speech, scored)
    return {f: GRID[int(np.argmin(balanced_error(total[i])))] for i, f in enumerate(FRONTS)}


def score(
    sessions: list[seg.Session], conds: list[str], rows: dict, thr: dict[str, float]
) -> tuple[dict, dict]:
    """``metric → front → array(session × condition × counts)`` and speaker-count errors."""
    shape = (len(sessions), len(conds), 4)
    m: dict = defaultdict(lambda: defaultdict(lambda: np.zeros(shape)))
    count_err: dict = defaultdict(lambda: np.zeros(shape[:2]))
    for i, s in enumerate(sessions):
        refs = {db: s.vad_reference(db) for db in RANGES}
        speech, scored, gap = refs[35.0]
        ref, dscored = s.diar_reference()
        for j, c in enumerate(conds):
            raw = rows[s.id, c, "none"]
            for f in FRONTS:
                row = rows[s.id, c, f]
                at = {"default": segments(row, DEFAULT), "tuned": segments(row, thr[f])}
                for name, segs in at.items():
                    hyp = seg.segments_to_mask(segs, s.n_frames)
                    m[f"vad/{name}"][f][i, j] = seg.vad_counts(hyp, speech, scored)
                    if name == "tuned":
                        for db in RANGES:
                            sp, sc, _ = refs[db]
                            m[f"vad/range{db:g}"][f][i, j] = seg.vad_counts(hyp, sp, sc)
                        # negatives = inserted silences only, which no energy rule can bias
                        certain = scored & (speech | gap)
                        m["vad/gaps"][f][i, j] = seg.vad_counts(hyp, speech, certain)
                a = seg.auc(frame_probs(row, s.n_frames)[scored], speech[scored])
                m["vad/auc"][f][i, j] = [a, 1, 0, 0]
                for k in ("known", "auto"):
                    for mode, source, segs in (
                        ("pipeline", row, at["default"]),
                        ("vad_only", raw, at["default"]),
                        ("vad_only_tuned", raw, at["tuned"]),
                        ("no_vad", row, None),
                    ):
                        turns = [
                            SpeakerTurn(start_s=a_, end_s=b_, speaker=spk)
                            for a_, b_, spk in source[k]
                        ]
                        if segs and turns:  # the old pipeline trimmed only when VAD found speech
                            turns = seg.clip_to_speech(turns, segs)
                        m[f"der/{k}/{mode}"][f][i, j] = seg.der_counts(turns, ref, dscored)
                count_err[f][i, j] = len({t[2] for t in row["auto"]}) - len(s.speakers)
    return m, count_err


def compare(a: np.ndarray, b: np.ndarray, stat, alpha: float, boot: np.ndarray) -> tuple:  # noqa: ANN001
    """``stat(b) − stat(a)`` with a bootstrap CI over sessions (first axis)."""
    a, b = a.sum(axis=1), b.sum(axis=1)
    d = stat(b[boot].sum(axis=1)) - stat(a[boot].sum(axis=1))
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return float(stat(b.sum(axis=0)) - stat(a.sum(axis=0))), float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true", help="preview; writes nothing")
    args = ap.parse_args()

    thr = tune(args.partial)
    sessions, conds, rows = load("test", args.partial)
    m, count_err = score(sessions, conds, rows, thr)
    boot = np.random.default_rng(0).integers(0, len(sessions), (10_000, len(sessions)))
    noisy = np.array([not c.startswith("clean") for c in conds])
    groups = {
        "noisy": noisy,
        "clean": ~noisy,
        "noisy_wb": noisy & np.array([c.endswith("wb") for c in conds]),
        "noisy_tel": noisy & np.array([c.endswith("tel") for c in conds]),
    }
    alpha = 0.05 / COMPARISONS
    summary: dict = {"sessions": len(sessions), "thresholds": thr, "alpha": alpha, "results": {}}
    for metric, by in m.items():
        kind = metric.split("/")[0]
        stat = mean_auc if metric == "vad/auc" else balanced_error if kind == "vad" else der
        res: dict = {}
        for f in FRONTS:
            res[f] = {}
            for g, mask in groups.items():
                if not mask.any():
                    continue
                a, b = by["none"][:, mask], by[f][:, mask]
                total = b.sum(axis=(0, 1))
                r = {"value": float(stat(total)), "counts": total.tolist()}
                if f != "none":
                    r["delta"], *r["ci"] = compare(a, b, stat, alpha, boot)
                res[f][g] = r
            res[f]["conditions"] = {}
            for j, c in enumerate(conds):
                a, b = by["none"][:, [j]], by[f][:, [j]]
                r = {"value": float(stat(b.sum(axis=(0, 1))))}
                if f != "none":
                    r["delta"], *r["ci"] = compare(a, b, stat, 0.05, boot)
                res[f]["conditions"][c] = r
        summary["results"][metric] = res
    summary["speaker_count"] = {
        f: {"exact": float((e[:, noisy] == 0).mean()), "bias": float(e[:, noisy].mean())}
        for f, e in count_err.items()
    }
    lines = render(summary, conds, int(noisy.sum()))
    if not args.partial:
        out = ROOT / "benchmarks"
        (out / "segmentation.md").write_text("\n".join(lines) + "\n")
        (out / "segmentation.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))


def render(s: dict, conds: list[str], n_noisy: int) -> list[str]:
    res = s["results"]
    higher_is_better = {"vad/auc"}

    def cell(metric: str, f: str, group: str = "noisy", cond: str | None = None) -> str:
        r = res[metric][f]["conditions"][cond] if cond else res[metric][f][group]
        is_auc = metric in higher_is_better
        v = f"{r['value']:.3f}" if is_auc else f"{r['value'] * 100:.1f}"
        if "delta" not in r:
            return v
        d = f"{r['delta']:+.3f}" if is_auc else f"{r['delta'] * 100:+.1f}"
        lo, hi = r["ci"]
        if lo > 0 or hi < 0:
            better = (r["delta"] > 0) == is_auc
            d = f"**{d} {'better' if better else 'worse'}**"
        return f"{v} ({d})"

    def table(title: str, columns: list[tuple[str, str]], group: str = "noisy") -> list[str]:
        head = " | ".join(h for h, _ in columns)
        out = ["", title, "", f"| Front-end | {head} |", "|---|" + "---|" * len(columns)]
        for f in FRONTS:
            cells = " | ".join(cell(metric, f, group) for _, metric in columns)
            out.append(f"| {label(f)} | {cells} |")
        return out

    lines = [
        "# Does enhancement help VAD or diarization?",
        "",
        f"{s['sessions']} synthetic conversations (LibriSpeech test-clean, 2–4 speakers, no "
        f"overlap) × {len(conds)} conditions × {len(FRONTS)} front-ends; {n_noisy} conditions "
        "are noisy. Values in %, Δ vs raw in points. **Bold** = the CI excludes zero: session "
        f"bootstrap, Bonferroni-corrected over {COMPARISONS} front-ends in pooled tables, "
        "uncorrected 95 % per condition.",
    ]
    vad = [
        ("error @ shipped 0.5", "vad/default"),
        ("error @ tuned threshold", "vad/tuned"),
        ("AUC (higher is better)", "vad/auc"),
    ]
    lines += table("## VAD: balanced error, (miss + false alarm) / 2, noisy", vad)
    lines += table("### Clean audio", vad, "clean")
    lines += [
        "",
        "### Operating points, noisy",
        "",
        "| Front-end | tuned threshold | miss @ 0.5 | FA @ 0.5 | miss @ tuned | FA @ tuned |",
        "|---|---|---|---|---|---|",
    ]
    for f in FRONTS:
        cells = [f"{s['thresholds'][f]:.2f}"]
        for metric in ("vad/default", "vad/tuned"):
            miss, sp, fa, ns = res[metric][f]["noisy"]["counts"]
            cells += [f"{miss / max(sp, 1) * 100:.1f}", f"{fa / max(ns, 1) * 100:.1f}"]
        lines.append(f"| {label(f)} | " + " | ".join(cells) + " |")
    sens = [(f"{db:g} dB", f"vad/range{db:g}") for db in RANGES]
    sens.append(("inserted gaps only", "vad/gaps"))
    lines += table("### Reference sensitivity, noisy, tuned threshold", sens)

    for k, title in (("known", "speaker count given"), ("auto", "speaker count estimated")):
        cols = [
            ("pipeline (both stages)", f"der/{k}/pipeline"),
            ("enhance for VAD only", f"der/{k}/vad_only"),
            ("same, tuned VAD", f"der/{k}/vad_only_tuned"),
            ("diarizer alone", f"der/{k}/no_vad"),
        ]
        lines += table(f"## Diarization error rate, noisy, {title}", cols)
        lines += table(f"### Clean audio, {title}", cols, "clean")
    lines += [
        "",
        "### Error breakdown, noisy, pipeline, speaker count given",
        "",
        "| Front-end | miss | false alarm | confusion | exact count (estimated) | count bias |",
        "|---|---|---|---|---|---|",
    ]
    for f in FRONTS:
        miss, fa, conf, total = res["der/known/pipeline"][f]["noisy"]["counts"]
        sc = s["speaker_count"][f]
        lines.append(
            f"| {label(f)} | {miss / total * 100:.1f} | {fa / total * 100:.1f} | "
            f"{conf / total * 100:.1f} | {sc['exact'] * 100:.0f} % | {sc['bias']:+.2f} |"
        )
    for metric, title in (
        ("vad/tuned", "VAD error, tuned threshold"),
        ("vad/auc", "VAD AUC"),
        ("der/known/pipeline", "DER, pipeline, speaker count given"),
        ("der/known/vad_only", "DER, enhancement for VAD only, speaker count given"),
    ):
        head = " | ".join(label(f) for f in FRONTS)
        lines += ["", f"## Per condition: {title}", "", f"| Condition | {head} |"]
        lines.append("|---|" + "---|" * len(FRONTS))
        for c in conds:
            lines.append(f"| `{c}` | " + " | ".join(cell(metric, f, cond=c) for f in FRONTS) + " |")
    return lines


if __name__ == "__main__":
    main()
