"""Train + evaluate the ASR-aware enhancement router from benchmark rows.

    python scripts/train_router.py --asr base.en

Learns a shallow multi-output regression tree mapping pre-diagnostics → ΔWER(enhancer vs
raw), then evaluates the *policy* (route to argmin predicted ΔWER, else raw) against
always-raw, always-<enhancer> and the per-input oracle, under two splits:

* GroupKFold by utterance (unseen speech, seen noise types)
* leave-one-noise-type-out (unseen noise type — the honest generalisation test)

Writes models/router/router.json (+ benchmarks/router_<asr>.md).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor, export_text

ROOT = Path(__file__).resolve().parents[1]
CHEAP = [
    "snr_db",
    "noise_variability_db",
    "noise_flatness",
    "bandwidth_hz",
    "noise_floor_dbfs",
    "active_ratio",
    "crest_db",
]
WITH_MOS = CHEAP + ["dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"]
ENH = ["gtcrn", "rnnoise", "deepfilternet3"]


def load_units(asr: str):  # noqa: ANN201
    rows = [json.loads(x) for x in (ROOT / "data" / "asr_bench" / f"{asr}.jsonl").open()]
    units: dict[tuple, dict] = defaultdict(dict)
    for r in rows:
        u = units[(r["utt"], r["cond"])]
        u["utt"], u["noise"], u["channel"], u["words"] = (
            r["utt"],
            r["noise"],
            r["channel"],
            r["ref_words"],
        )
        u["feats"] = {k[2:]: r[k] for k in r if k.startswith("f_")}
        u.setdefault("err", {})[r["enhancer"]] = r["errors"]
    units = {k: v for k, v in units.items() if all(e in v["err"] for e in ["none", *ENH])}
    return list(units.values())


def matrix(units: list[dict], feats: list[str], medians: dict[str, float]):  # noqa: ANN201
    X = np.array(
        [
            [u["feats"][f] if u["feats"][f] is not None else medians[f] for f in feats]
            for u in units
        ],
        dtype=float,
    )
    Y = np.array(
        [[(u["err"][e] - u["err"]["none"]) / max(u["words"], 1) for e in ENH] for u in units]
    )
    return X, Y


def fit(X, Y, depth: int, leaf: int) -> DecisionTreeRegressor:  # noqa: ANN001
    return DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=0).fit(X, Y)


def policy_errors(units, pred: np.ndarray, margin: float) -> np.ndarray:  # noqa: ANN001
    """Errors per unit when routing on predicted ΔWER (enhance only if < −margin)."""
    out = []
    for u, p in zip(units, pred, strict=True):
        j = int(np.argmin(p))
        out.append(u["err"][ENH[j]] if p[j] < -margin else u["err"]["none"])
    return np.array(out)


def evaluate(units, feats, splits, depth, leaf, margin, medians):  # noqa: ANN001, ANN201
    X, Y = matrix(units, feats, medians)
    routed = np.zeros(len(units))
    for tr, te in splits:
        tree = fit(X[tr], Y[tr], depth, leaf)
        routed[te] = policy_errors([units[i] for i in te], tree.predict(X[te]), margin)
    return routed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", default="base.en")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--leaf", type=int, default=40)
    ap.add_argument("--margin-pp", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "router" / "router.json",
                    help="where to write the policy (default: the deployed router)")  # fmt: skip
    args = ap.parse_args()
    margin = args.margin_pp / 100

    units = load_units(args.asr)
    words = np.array([u["words"] for u in units])
    medians = {
        f: float(np.nanmedian([u["feats"][f] for u in units if u["feats"][f] is not None]))
        for f in WITH_MOS
    }
    base = {e: np.array([u["err"][e] for u in units]) for e in ["none", *ENH]}
    oracle = np.array([min(u["err"].values()) for u in units])

    def wer(err: np.ndarray, m: np.ndarray | None = None) -> float:
        if m is None:
            return float(err.sum() / words.sum())
        return float(err[m].sum() / words[m].sum())

    groups_utt = [u["utt"] for u in units]
    noises = sorted({u["noise"] for u in units if u["noise"] != "clean"})
    gkf = list(GroupKFold(n_splits=5).split(np.zeros(len(units)), groups=groups_utt))
    # leave-one-noise-type-out: train on other noises (+clean), test on the held-out noise
    lono = [
        (
            np.array([i for i, u in enumerate(units) if u["noise"] != n]),
            np.array([i for i, u in enumerate(units) if u["noise"] == n]),
        )
        for n in noises
    ]
    noisy = np.array([u["noise"] != "clean" for u in units])

    results = {}
    for tag, feats in (("cheap", CHEAP), ("with_dnsmos", WITH_MOS)):
        r_utt = evaluate(units, feats, gkf, args.depth, args.leaf, margin, medians)
        r_lono = evaluate(units, feats, lono, args.depth, args.leaf, margin, medians)
        results[tag] = {"cv_utt": r_utt, "lono": r_lono}

    lines = [
        f"# Enhancement router — Whisper `{args.asr}`",
        "",
        f"{len(units)} (utterance, condition) units, {len(noises)} noise types. Corpus "
        "WER (%) of each policy; *routed* policies are cross-validated (never scored on "
        "the data they were trained on).",
        "",
        "| Policy | all units | noisy only | LONO (unseen noise type) |",
        "|---|---|---|---|",
    ]
    lono_mask = np.zeros(len(units), bool)
    for _, te in lono:
        lono_mask[te] = True

    def row(name: str, err: np.ndarray, err_lono: np.ndarray | None = None) -> None:
        lono_val = wer(err_lono if err_lono is not None else err, lono_mask)
        lines.append(
            f"| {name} | {wer(err) * 100:.2f} | {wer(err, noisy) * 100:.2f} | "
            f"{lono_val * 100:.2f} |"
        )

    row("always raw (no enhancement)", base["none"])
    for e in ENH:
        row(f"always {e}", base[e])
    for tag in results:
        row(f"**router ({tag.replace('_', ' + ')})**", results[tag]["cv_utt"], results[tag]["lono"])
    row("oracle (best per input, unattainable)", oracle)

    # ---- final model: cheap features unless DNSMOS features clearly help ----
    gain = wer(results["cheap"]["lono"], lono_mask) - wer(results["with_dnsmos"]["lono"], lono_mask)
    feats = WITH_MOS if gain > 0.002 else CHEAP
    X, Y = matrix(units, feats, medians)
    tree = fit(X, Y, args.depth, args.leaf)
    t = tree.tree_
    nodes = []
    for i in range(t.node_count):
        if t.children_left[i] == -1:
            nodes.append(
                {"value": [float(v) for v in t.value[i][:, 0]], "n": int(t.n_node_samples[i])}
            )
        else:
            nodes.append(
                {
                    "feature": int(t.feature[i]),
                    "threshold": float(t.threshold[i]),
                    "left": int(t.children_left[i]),
                    "right": int(t.children_right[i]),
                }
            )
    spec = {
        "name": f"whisper-{args.asr}/tree-d{args.depth}",
        "asr": f"whisper-{args.asr}",
        "features": feats,
        "enhancers": ENH,
        "nodes": nodes,
        "medians": {f: medians[f] for f in feats},
        "margin_pp": args.margin_pp,
        "meta": {
            "units": len(units),
            "noise_types": noises,
            "feature_set": "with_dnsmos" if feats is WITH_MOS else "cheap",
            "cv_wer": {
                tag: {"cv_utt": wer(r["cv_utt"]), "lono": wer(r["lono"], lono_mask)}
                for tag, r in results.items()
            },
            "baselines": {e: wer(base[e]) for e in base} | {"oracle": wer(oracle)},
        },
    }
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, indent=1))
    rules = export_text(tree, feature_names=feats, decimals=2)
    lines += [
        "",
        f"Deployed feature set: **{spec['meta']['feature_set']}** "
        f"(DNSMOS features change LONO WER by {-gain * 100:+.2f} pp). "
        "Leaf values = predicted ΔWER for [GTCRN, RNNoise, DFN3]:",
        "",
        "```",
        rules,
        "```",
    ]
    (ROOT / "benchmarks" / f"router_{args.asr}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
