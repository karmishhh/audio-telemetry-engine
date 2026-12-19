"""ASR-aware enhancement routing (``enhancer="auto"``).

Denoisers make audio *sound* better but can make it *recognise* worse: on our benchmark
(scripts/asr_benchmark.py) enhancement raised Whisper's WER in every noisy condition,
even while DNSMOS improved. The router decides per input — from the pre-diagnostics the
pipeline already computes (blind SNR, noise variability/flatness, bandwidth, …) —
which front-end minimises expected WER, including "none".

The policy is a shallow multi-output regression tree (trained by scripts/train_router.py)
predicting ΔWER vs. raw for each enhancer, exported to JSON: no ML runtime at inference,
and every decision carries the human-readable path that produced it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from audio_telemetry.config import get_settings
from audio_telemetry.schemas import QualityReport

FEATURE_LABELS = {
    "snr_db": ("SNR", "dB"),
    "noise_variability_db": ("noise variability", "dB"),
    "noise_flatness": ("noise flatness", ""),
    "bandwidth_hz": ("bandwidth", "Hz"),
    "noise_floor_dbfs": ("noise floor", "dBFS"),
    "active_ratio": ("active speech", ""),
    "crest_db": ("crest factor", "dB"),
    "dnsmos_sig": ("DNSMOS SIG", ""),
    "dnsmos_bak": ("DNSMOS BAK", ""),
    "dnsmos_ovrl": ("DNSMOS OVRL", ""),
}


def features_from_report(q: QualityReport) -> dict[str, float | None]:
    d = q.dnsmos
    return {
        "snr_db": q.snr_db,
        "noise_variability_db": q.noise_variability_db,
        "noise_flatness": q.noise_flatness,
        "bandwidth_hz": q.effective_bandwidth_hz,
        "noise_floor_dbfs": q.noise_floor_dbfs,
        "active_ratio": q.silence.active_ratio,
        "crest_db": q.crest_factor_db,
        "dnsmos_sig": d.sig if d else None,
        "dnsmos_bak": d.bak if d else None,
        "dnsmos_ovrl": d.ovrl if d else None,
    }


@dataclass
class RoutingDecision:
    enhancer: str
    reason: str
    predicted_delta_wer_pp: dict[str, float] = field(default_factory=dict)
    path: list[str] = field(default_factory=list)
    router: str = ""

    def as_dict(self) -> dict:
        return {
            "requested": "auto",
            "chosen": self.enhancer,
            "reason": self.reason,
            "predicted_delta_wer_pp": self.predicted_delta_wer_pp,
            "path": self.path,
            "router": self.router,
        }


def _value(feature: str, value: float) -> str:
    unit = FEATURE_LABELS.get(feature, (feature, ""))[1]
    if unit == "Hz":
        return f"{value / 1000:.1f} kHz"
    return f"{value:.2f}{(' ' + unit) if unit else ''}"


def _fmt(feature: str, value: float) -> str:
    return f"{FEATURE_LABELS.get(feature, (feature, ''))[0]} {_value(feature, value)}"


class Router:
    def __init__(self, spec: dict) -> None:
        self.spec = spec
        self.features: list[str] = spec["features"]
        self.enhancers: list[str] = spec["enhancers"]
        self.nodes: list[dict] = spec["nodes"]
        self.medians: dict[str, float] = spec.get("medians", {})
        self.margin_pp: float = spec.get("margin_pp", 0.5)
        self.name = spec.get("name", "router")

    def decide(self, feats: dict[str, float | None], available: set[str]) -> RoutingDecision:
        x = {f: (feats.get(f) if feats.get(f) is not None else self.medians.get(f, 0.0))
             for f in self.features}  # fmt: skip
        node, path = self.nodes[0], []
        while "value" not in node:
            f, t = self.features[node["feature"]], node["threshold"]
            go_left = x[f] <= t
            path.append(f"{_fmt(f, x[f])} {'≤' if go_left else '>'} {_value(f, t)}")
            node = self.nodes[node["left"] if go_left else node["right"]]
        deltas = {e: round(v * 100, 2) for e, v in zip(self.enhancers, node["value"], strict=True)}
        usable = {e: d for e, d in deltas.items() if e in available}
        best = min(usable, key=usable.get) if usable else None
        if best is None or usable[best] > -self.margin_pp:
            choice = "none"
            why = (f"no enhancer predicted to cut WER by ≥ {self.margin_pp} pp"
                   if best else "no enhancer available")  # fmt: skip
        else:
            choice = best
            why = f"{best} predicted ΔWER {usable[best]:+.1f} pp vs. raw"
        return RoutingDecision(
            enhancer=choice,
            reason=f"{why} ({'; '.join(path) or 'root'})",
            predicted_delta_wer_pp=deltas,
            path=path,
            router=self.name,
        )


def router_path() -> Path:
    return get_settings().models_dir / "router" / "router.json"


@lru_cache(maxsize=1)
def get_router() -> Router | None:
    p = router_path()
    return Router(json.loads(p.read_text())) if p.exists() else None
