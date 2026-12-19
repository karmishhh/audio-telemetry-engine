"""Analyse data/asr_bench/<asr>.jsonl → benchmarks/asr_<asr>.md (+ .json).

    python scripts/asr_report.py --asr base.en

Reports corpus WER per condition × enhancer with utterance-bootstrap 95 % CIs, the paired
WER change vs. no enhancement (Δ, with paired-bootstrap CI; bold = CI excludes 0), and
whether perceptual quality gains (DNSMOS OVRL) predict ASR gains at all.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from audio_telemetry.eval.wer import bootstrap_ci, corpus_wer, paired_delta_ci

ROOT = Path(__file__).resolve().parents[1]
ENH_ORDER = ["none", "gtcrn", "rnnoise", "deepfilternet3"]
SHORT = {"none": "raw", "gtcrn": "GTCRN", "rnnoise": "RNNoise", "deepfilternet3": "DFN3"}


def load(asr: str) -> list[dict]:
    path = ROOT / "data" / "asr_bench" / f"{asr}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def table(rows: list[dict]):  # noqa: ANN201
    """cond → enhancer → (errors[], words[]) aligned by utterance."""
    by: dict[str, dict[str, dict[str, tuple[int, int]]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        by[r["cond"]][r["enhancer"]][r["utt"]] = (r["errors"], r["ref_words"])
    out = {}
    for cond, enh in by.items():
        utts = sorted(set.intersection(*(set(v) for v in enh.values())))
        out[cond] = {
            e: (np.array([enh[e][u][0] for u in utts]), np.array([enh[e][u][1] for u in utts]))
            for e in enh
        }
    return out


def cond_sort_key(c: str) -> tuple:
    name, channel = c.split("|")
    noise, _, snr = name.partition("@")
    return (channel != "wb", noise != "clean", noise, -int(snr or 99))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", default="base.en")
    args = ap.parse_args()
    rows = load(args.asr)
    tab = table(rows)
    enhancers = [e for e in ENH_ORDER if any(e in v for v in tab.values())]
    conds = sorted(tab, key=cond_sort_key)
    n_utt = len({r["utt"] for r in rows})

    lines = [
        f"# ASR-in-the-loop benchmark — Whisper `{args.asr}`",
        "",
        f"{n_utt} LibriSpeech test-clean utterances × {len(conds)} conditions × "
        f"{len(enhancers)} front-ends ({len(rows)} decodes). Corpus WER (%) with utterance-"
        "bootstrap 95 % CI; Δ = paired change vs. raw audio (pp). **Bold Δ** = the 95 % CI "
        "excludes zero. Noise: MS-SNSD test clips; `tel` = 8 kHz G.711 μ-law channel.",
        "",
        "| Condition | " + " | ".join(SHORT[e] for e in enhancers) + " |",
        "|---|" + "---|" * len(enhancers),
    ]
    summary: dict = {"asr": args.asr, "utterances": n_utt, "conditions": {}}
    wins: dict[str, int] = defaultdict(int)
    for cond in conds:
        base_e, words = tab[cond]["none"]
        cells, res = [], {}
        for e in enhancers:
            err, _ = tab[cond][e]
            w = corpus_wer(err, words)
            lo, hi = bootstrap_ci(err, words)
            res[e] = {"wer": w, "ci": [lo, hi]}
            if e == "none":
                cells.append(f"{w * 100:.1f} ({lo * 100:.1f}–{hi * 100:.1f})")
                continue
            d, dlo, dhi = paired_delta_ci(base_e, err, words)
            res[e]["delta"] = d
            res[e]["delta_ci"] = [dlo, dhi]
            sig = dlo > 0 or dhi < 0
            txt = f"{d * 100:+.1f}"
            cells.append(f"{w * 100:.1f} (Δ {'**' + txt + '**' if sig else txt})")
            if sig and d < 0:
                wins[e] += 1
        summary["conditions"][cond] = res
        lines.append(f"| `{cond}` | " + " | ".join(cells) + " |")

    # ---- overall (all noisy conditions pooled) ----
    lines += ["", "## Pooled over all noisy conditions", ""]
    pooled = {}
    noisy = [c for c in conds if not c.startswith("clean")]
    base = np.concatenate([tab[c]["none"][0] for c in noisy])
    words = np.concatenate([tab[c]["none"][1] for c in noisy])
    for e in enhancers:
        err = np.concatenate([tab[c][e][0] for c in noisy])
        w = corpus_wer(err, words)
        d, dlo, dhi = paired_delta_ci(base, err, words)
        pooled[e] = {"wer": w, "delta": d, "delta_ci": [dlo, dhi], "sig_wins": wins.get(e, 0)}
        lines.append(
            f"- **{SHORT[e]}**: WER {w * 100:.2f}%"
            + (
                ""
                if e == "none"
                else f", Δ {d * 100:+.2f} pp (95 % CI {dlo * 100:+.2f} … "
                f"{dhi * 100:+.2f}); significantly better in {wins.get(e, 0)}/{len(noisy)} "
                "conditions"
            )  # fmt: skip
        )
    summary["pooled_noisy"] = pooled

    # ---- does perceived quality predict recognisability? ----
    d_mos, d_wer = [], []
    for r in rows:
        if r["enhancer"] == "none" or r["f_dnsmos_ovrl"] is None or r["post_dnsmos_ovrl"] is None:
            continue
        raw = next(
            (x for x in rows if x["utt"] == r["utt"] and x["cond"] == r["cond"]
             and x["enhancer"] == "none"), None)  # fmt: skip
        if raw:
            d_mos.append(r["post_dnsmos_ovrl"] - r["f_dnsmos_ovrl"])
            d_wer.append((r["errors"] - raw["errors"]) / max(r["ref_words"], 1))
    if d_mos:
        rho, p = spearmanr(d_mos, d_wer)
        improved = np.array(d_mos) > 0.3
        worse_asr = np.array(d_wer) > 0
        frac = float(np.mean(worse_asr[improved])) if improved.any() else float("nan")
        summary["dnsmos_vs_wer"] = {"spearman_rho": float(rho), "p": float(p),
                                     "frac_worse_asr_when_mos_up": frac}  # fmt: skip
        lines += [
            "",
            "## Does a better DNSMOS mean better ASR?",
            "",
            f"Spearman ρ between ΔDNSMOS-OVRL and ΔWER per (utterance, condition, enhancer): "
            f"**{rho:+.2f}** (p = {p:.1g}, n = {len(d_mos)}). When an enhancer raised OVRL "
            f"by > 0.3, WER still got *worse* in **{frac * 100:.0f}%** of cases.",
        ]

    out_md = ROOT / "benchmarks" / f"asr_{args.asr}.md"
    out_md.write_text("\n".join(lines) + "\n")
    (ROOT / "benchmarks" / f"asr_{args.asr}.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
