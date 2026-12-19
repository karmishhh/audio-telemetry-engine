"""Benchmark the enhancement backends: quality (SI-SDR, DNSMOS) vs. speed (RTF, latency).

    python scripts/fetch_test_audio.py && python scripts/benchmark.py [--seconds 20]

Clean reference: real English read speech (tests/data/silero_test.wav). Noise conditions:
pink, white, and babble (overlapped 4-speaker recording), mixed at 0/5/10 dB, plus a
telephony condition (5 dB pink → 8 kHz G.711 μ-law). Writes benchmarks/results.{md,json}.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from audio_telemetry import synth
from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.processors import diagnostics as dx
from audio_telemetry.processors import g711
from audio_telemetry.processors.codec import ingest
from audio_telemetry.processors.dnsmos import get_default_scorer
from audio_telemetry.processors.enhancer import ENHANCERS, available_enhancers, get_enhancer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
OUT = ROOT / "benchmarks"


def load(name: str) -> AudioSignal:
    return ingest((DATA / name).read_bytes()).working


def babble(n: int, seed: int = 0) -> np.ndarray:
    src = load("0-four-speakers-zh.wav").samples
    rng = np.random.default_rng(seed)
    out = np.zeros(n, np.float64)
    for _ in range(4):  # four overlapped, randomly offset copies ≈ cafeteria babble
        start = int(rng.integers(0, max(src.size - n, 1)))
        seg = src[start : start + n]
        out[: seg.size] += seg
    return out


def mix(clean: AudioSignal, noise: np.ndarray, snr_db: float) -> AudioSignal:
    x = clean.samples.astype(np.float64)
    active = np.abs(x) > 0.01
    p_sig = np.mean(x[active] ** 2)
    noise = noise[: x.size] * np.sqrt(p_sig / (np.mean(noise[: x.size] ** 2) * 10 ** (snr_db / 10)))
    y = x + noise
    return AudioSignal((y / max(1.0, np.abs(y).max() / 0.99)).astype(np.float32), clean.sample_rate)


def telephony(sig: AudioSignal) -> AudioSignal:
    nb = sig.resample(8_000).samples
    return AudioSignal(g711.mulaw_decode(g711.mulaw_encode(nb)), 8_000)


def time_rtf(name: str, sig: AudioSignal, repeats: int = 3) -> tuple[np.ndarray, float]:
    enh = get_enhancer(name)
    x = sig.standardize(enh.sample_rate).samples
    enh.enhance(x[: enh.sample_rate])  # warm-up
    times, y = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        y = enh.enhance(x)
        times.append(time.perf_counter() - t0)
    rtf = statistics.median(times) / (x.size / enh.sample_rate)
    return AudioSignal(y, enh.sample_rate).standardize(16_000).samples, rtf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20.0)
    args = ap.parse_args()

    clean = load("silero_test.wav")
    clean = AudioSignal(clean.samples[: int(args.seconds * 16_000)], 16_000)
    n = clean.num_frames
    noises = {
        "pink": synth.noise_like(n, "pink", seed=1),
        "white": synth.noise_like(n, "white", seed=2),
        "babble": babble(n),
    }
    conditions: list[tuple[str, AudioSignal, bool]] = []
    for kind, noise in noises.items():
        for snr in (0, 5, 10):
            conditions.append((f"{kind} {snr} dB", mix(clean, noise, snr), False))
    conditions.append(
        ("pink 5 dB → G.711 μ-law 8k", telephony(mix(clean, noises["pink"], 5)), True)
    )

    scorer = get_default_scorer()
    backends = [b for b, info in available_enhancers().items() if info["available"]]
    rows, rtfs = [], {b: [] for b in backends}
    for cond, noisy, narrow in conditions:
        ref = clean.resample(8_000).resample(16_000).samples if narrow else clean.samples
        noisy16 = noisy.standardize(16_000).samples[:n]
        base = {
            "condition": cond, "backend": "noisy",
            "si_sdr": dx.si_sdr(ref, noisy16),
            **(scorer.score(AudioSignal(noisy16, 16_000)).model_dump() if scorer else {}),
        }  # fmt: skip
        rows.append(base)
        for b in backends:
            y, rtf = time_rtf(b, noisy)
            rtfs[b].append(rtf)
            row = {"condition": cond, "backend": b, "si_sdr": dx.si_sdr(ref, y[:n]), "rtf": rtf}
            if scorer:
                row.update(scorer.score(AudioSignal(y[:n], 16_000)).model_dump())
            row["si_sdr_i"] = row["si_sdr"] - base["si_sdr"]
            rows.append(row)
            print(f"{cond:28s} {b:15s} SI-SDRi {row['si_sdr_i']:+6.2f} dB  "
                  f"OVRL {row.get('ovrl', float('nan')):.2f}  RTF {rtf:.4f}")  # fmt: skip

    # ---- summary ----
    def avg(b: str, k: str) -> float:
        vals = [r[k] for r in rows if r["backend"] == b and k in r]
        return float(np.mean(vals)) if vals else float("nan")

    machine = f"{platform.machine()} / {platform.system()} {platform.release()}"
    lines = [
        f"Machine: `{machine}`, CPU only. Clean speech: {args.seconds:.0f} s of read English "
        f"speech; {len(conditions)} noise conditions. RTF = median of 3 warm runs.",
        "",
        "| Backend | Native SR | Alg. latency | RTF (CPU) | SI-SDRi | DNSMOS SIG | BAK | OVRL |",
        "|---|---|---|---|---|---|---|---|",
        f"| noisy input | – | – | – | 0.00 | {avg('noisy', 'sig'):.2f} | "
        f"{avg('noisy', 'bak'):.2f} | {avg('noisy', 'ovrl'):.2f} |",
    ]
    for b in backends:
        cls = ENHANCERS[b]
        lines.append(
            f"| {b} | {cls.sample_rate // 1000} kHz | {cls.algorithmic_latency_ms:.0f} ms | "
            f"{statistics.median(rtfs[b]):.3f} | {avg(b, 'si_sdr_i'):+.2f} | {avg(b, 'sig'):.2f} | "
            f"{avg(b, 'bak'):.2f} | {avg(b, 'ovrl'):.2f} |"
        )
    lines += ["", "Per condition (SI-SDRi dB / DNSMOS OVRL):", "",
              "| Condition | " + " | ".join(backends) + " |",
              "|---|" + "---|" * len(backends)]  # fmt: skip
    for cond, _, _ in conditions:
        cells = []
        for b in backends:
            r = next(r for r in rows if r["condition"] == cond and r["backend"] == b)
            cells.append(f"{r['si_sdr_i']:+.1f} / {r.get('ovrl', float('nan')):.2f}")
        lines.append(f"| {cond} | " + " | ".join(cells) + " |")

    OUT.mkdir(exist_ok=True)
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    (OUT / "results.json").write_text(json.dumps({"machine": machine, "rows": rows}, indent=1))
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
