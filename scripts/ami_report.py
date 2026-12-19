"""AMI VAD / diarization results → benchmarks/segmentation_ami.md (+ .json).

    python scripts/ami_report.py
    python scripts/ami_report.py --partial   # preview of an unfinished run (stdout only)

Real meetings, so unlike the synthetic benchmark there is overlapping speech, reverberation
and real room noise, and one condition per meeting (as recorded). DER is reported with
overlap scored and no collar (the convention of published AMI numbers) and with a 0.25 s
collar. CIs resample meetings; the 4 meetings of a series share their speakers.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from ami_benchmark import FRONTS, OUT
from segmentation_report import (
    DEFAULT,
    balanced_error,
    compare,
    der,
    frame_probs,
    mean_auc,
    segments,
)

from audio_telemetry.eval import ami
from audio_telemetry.eval import segmentation as seg
from audio_telemetry.schemas import SpeakerTurn

ROOT = Path(__file__).resolve().parents[1]
SHORT = {"none": "raw", "rnnoise": "RNNoise", "deepfilternet3": "DFN3"}
COLLARS = (0.0, 0.25)
COMPARISONS = len(FRONTS) - 1
TRIM_THRESHOLDS = (0.5, 0.35, 0.2, 0.1)


def label(front: str) -> str:
    name, _, w = front.partition("@")
    return SHORT[name] + (f" {float(w) * 100:.0f}%" if w else "")


def clipped(turns: list, segs: list) -> list:
    turns = [SpeakerTurn(start_s=a, end_s=b, speaker=k) for a, b, k in turns]
    if segs and turns:  # the old pipeline trimmed only when VAD found speech
        return seg.clip_to_speech(turns, segs)
    return turns


def score(meetings: list[ami.Meeting], rows: dict) -> tuple[dict, dict]:
    """``metric → front → array(meeting × 1 × counts)``, and estimated-count errors."""
    m: dict = defaultdict(lambda: defaultdict(lambda: np.zeros((len(meetings), 1, 4))))
    count_err: dict = defaultdict(lambda: np.zeros(len(meetings)))
    for i, mt in enumerate(meetings):
        raw = rows[mt.id, "none"]
        n = mt.n_frames(raw["duration_s"])
        ref = mt.reference(n)
        speech, vscored = mt.vad_reference(n)
        dscored = {c: mt.diar_scored(n, c) for c in COLLARS}
        for f in FRONTS:
            row = rows[mt.id, f]
            segs = segments(row, DEFAULT)
            m["vad/default"][f][i, 0] = seg.vad_counts(
                seg.segments_to_mask(segs, n), speech, vscored
            )
            p = frame_probs(row, n)
            m["vad/auc"][f][i, 0] = [seg.auc(p[vscored], speech[vscored]), 1, 0, 0]
            for k in ("known", "auto"):
                hyps = {
                    "pipeline": clipped(row[k], segs),
                    "vad_only": clipped(raw[k], segs),
                    "no_vad": clipped(row[k], []),
                }
                for mode, turns in hyps.items():
                    for c in COLLARS:
                        m[f"der{c:g}/{k}/{mode}"][f][i, 0] = seg.der_counts(turns, ref, dscored[c])
            count_err[f][i] = len({t[2] for t in row["auto"]}) - len(mt.speakers)
        for thr in TRIM_THRESHOLDS:  # does any VAD threshold make trimming pay off?
            for f in ("none", "rnnoise@1"):
                segs = segments(rows[mt.id, f], thr)
                c = seg.der_counts(clipped(raw["known"], segs), ref, dscored[0.0])
                m[f"trim/{thr:g}"][f][i, 0] = c
    return m, count_err


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true", help="preview; writes nothing")
    args = ap.parse_args()

    rows = {(r["meeting"], r["front"]): r for r in map(json.loads, OUT.open())}
    every = ami.meetings()
    meetings = [mt for mt in every if all((mt.id, f) in rows for f in FRONTS)]
    if not meetings or (len(meetings) < len(every) and not args.partial):
        raise SystemExit(f"{len(meetings)}/{len(every)} meetings complete (try --partial)")
    m, count_err = score(meetings, rows)
    boot = np.random.default_rng(0).integers(0, len(meetings), (10_000, len(meetings)))
    alpha = 0.05 / COMPARISONS
    hours = sum(rows[mt.id, "none"]["duration_s"] for mt in meetings) / 3600
    summary: dict = {"meetings": [mt.id for mt in meetings], "hours": hours, "alpha": alpha,
                     "results": {}}  # fmt: skip
    for metric, by in m.items():
        kind = metric.split("/")[0]  # not a substring test: "vad_only" is a DER mode
        stat = mean_auc if metric == "vad/auc" else balanced_error if kind == "vad" else der
        res: dict = {}
        for f in [f for f in FRONTS if f in by]:
            total = by[f].sum(axis=(0, 1))
            r = {"value": float(stat(total)), "counts": total.tolist(),
                 "per_meeting": [float(stat(c)) for c in by[f][:, 0]]}  # fmt: skip
            if f != "none":
                r["delta"], *r["ci"] = compare(by["none"], by[f], stat, alpha, boot)
            res[f] = r
        summary["results"][metric] = res
    summary["speaker_count"] = {
        f: {"exact": float((e == 0).mean()), "bias": float(e.mean())} for f, e in count_err.items()
    }
    lines = render(summary, meetings)
    if not args.partial:
        (ROOT / "benchmarks" / "segmentation_ami.md").write_text("\n".join(lines) + "\n")
        (ROOT / "benchmarks" / "segmentation_ami.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))


def render(s: dict, meetings: list[ami.Meeting]) -> list[str]:
    res = s["results"]

    def cell(metric: str, f: str) -> str:
        r = res[metric][f]
        auc = metric == "vad/auc"
        v = f"{r['value']:.3f}" if auc else f"{r['value'] * 100:.1f}"
        if "delta" not in r:
            return v
        d = f"{r['delta']:+.3f}" if auc else f"{r['delta'] * 100:+.1f}"
        lo, hi = r["ci"]
        if lo > 0 or hi < 0:
            d = f"**{d} {'better' if (r['delta'] > 0) == auc else 'worse'}**"
        return f"{v} ({d})"

    def table(title: str, columns: list[tuple[str, str]]) -> list[str]:
        out = ["", title, "", "| Front-end | " + " | ".join(h for h, _ in columns) + " |"]
        out.append("|---|" + "---|" * len(columns))
        out += [f"| {label(f)} | " + " | ".join(cell(mt, f) for _, mt in columns) + " |"
                for f in FRONTS]  # fmt: skip
        return out

    lines = [
        "# VAD and diarization on real meetings (AMI)",
        "",
        f"{len(meetings)} AMI test meetings ({s['hours']:.1f} h; single distant microphone; "
        "3–4 speakers; real overlap, reverberation and room noise) × "
        f"{len(FRONTS)} front-ends. Reference: pyannote AMI-diarization-setup `only_words`. "
        "Values in %, Δ vs raw in points. **Bold** = the CI excludes zero: meeting "
        f"bootstrap, Bonferroni-corrected over {COMPARISONS} front-ends. Meetings come in "
        "series of 4 that share speakers, so the CIs are somewhat optimistic.",
    ]
    lines += table(
        "## VAD (shipped 0.5 threshold)",
        [("balanced error", "vad/default"), ("AUC (higher is better)", "vad/auc")],
    )
    lines += ["", "| Front-end | miss | false alarm |", "|---|---|---|"]
    for f in FRONTS:
        miss, sp, fa, ns = res["vad/default"][f]["counts"]
        lines.append(f"| {label(f)} | {miss / sp * 100:.1f} | {fa / ns * 100:.1f} |")
    for c, ctitle in ((0.0, "no collar, overlap scored"), (0.25, "0.25 s collar")):
        for k, ktitle in (("known", "speaker count given"), ("auto", "speaker count estimated")):
            lines += table(
                f"## DER, {ktitle}, {ctitle}",
                [
                    ("both stages enhanced", f"der{c:g}/{k}/pipeline"),
                    ("enhance for VAD only", f"der{c:g}/{k}/vad_only"),
                    ("diarizer alone", f"der{c:g}/{k}/no_vad"),
                ],
            )
    lines += [
        "",
        "### Error breakdown, speaker count given, no collar, both stages enhanced",
        "",
        "| Front-end | miss | false alarm | confusion | exact count (estimated) | count bias |",
        "|---|---|---|---|---|---|",
    ]
    for f in FRONTS:
        miss, fa, conf, total = res["der0/known/pipeline"][f]["counts"]
        sc = s["speaker_count"][f]
        lines.append(
            f"| {label(f)} | {miss / total * 100:.1f} | {fa / total * 100:.1f} | "
            f"{conf / total * 100:.1f} | {sc['exact'] * 100:.0f} % | {sc['bias']:+.2f} |"
        )
    lines += [
        "",
        "## Trimming turns to VAD speech: DER by VAD threshold",
        "",
        "Speaker count given, raw-audio turns, no collar. VAD on raw or RNNoise 100% audio.",
        "",
        "| VAD threshold | VAD on raw | VAD on RNNoise 100% |",
        "|---|---|---|",
    ]
    for thr in TRIM_THRESHOLDS:
        r = res[f"trim/{thr:g}"]
        lines.append(f"| {thr:g} | {r['none']['value'] * 100:.1f} | "
                     f"{r['rnnoise@1']['value'] * 100:.1f} |")  # fmt: skip
    lines.append(f"| not trimmed | {res['der0/known/no_vad']['none']['value'] * 100:.1f} | |")
    for metric, title in (
        ("der0/known/pipeline", "DER, count given, both stages enhanced, no collar"),
        ("der0/known/vad_only", "DER, count given, enhance for VAD only, no collar"),
        ("der0/auto/pipeline", "DER, count estimated, both stages enhanced, no collar"),
    ):
        lines += ["", f"## Per meeting: {title}", ""]
        lines.append("| Meeting | " + " | ".join(label(f) for f in FRONTS) + " |")
        lines.append("|---|" + "---|" * len(FRONTS))
        for i, mt in enumerate(meetings):
            vals = [f"{res[metric][f]['per_meeting'][i] * 100:.1f}" for f in FRONTS]
            lines.append(f"| {mt.id} | " + " | ".join(vals) + " |")
    return lines


if __name__ == "__main__":
    main()
