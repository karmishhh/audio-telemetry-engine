"""ASR-in-the-loop benchmark: WER of raw vs. enhanced audio across noise, SNR and channel.

    python scripts/fetch_eval_data.py
    python scripts/asr_benchmark.py --asr base.en --n 60 --workers 2     # ~1 h on an M1 Air
    python scripts/asr_benchmark.py --asr small.en --n 30 --quick       # stronger-model check
    python scripts/asr_benchmark.py --quick --blend 0.25,0.5            # dry/wet mixes

Each (utterance, condition) is mixed deterministically, described with the engine's own
pre-diagnostics (the features the router will see in production), then decoded raw and
through every enhancer. Rows are appended to data/asr_bench/<asr>.jsonl, so the run is
resumable; analysis lives in scripts/asr_report.py.

``--blend`` decodes dry/wet mixes ``w·enhanced + (1−w)·raw`` instead (rows named
``<enhancer>@<w>``, written to ``<asr>.blend.jsonl``). Raw and fully-wet results are
deterministic, so they are joined from the main run rather than decoded again.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "asr_bench"
SNRS = (0, 5, 10, 20)
NOISES = ("aircon", "vacuum", "typing", "babble")


def conditions(quick: bool) -> list[dict]:
    conds = [{"id": "clean|wb", "noise": None, "snr": None, "channel": "wb"}]
    snrs = (5, 10) if quick else SNRS
    for noise in NOISES:
        for snr in snrs:
            conds.append({"id": f"{noise}@{snr}|wb", "noise": noise, "snr": snr, "channel": "wb"})
    conds.append({"id": "clean|tel", "noise": None, "snr": None, "channel": "tel"})
    for noise in NOISES:
        conds.append({"id": f"{noise}@10|tel", "noise": noise, "snr": 10, "channel": "tel"})
    return conds


# ------------------------------------------------------------------------------ worker

_W: dict = {}


def _init(asr_model: str, asr_threads: int, ort_threads: int, device: str = "cpu") -> None:
    os.environ["ATE_ONNX_THREADS"] = str(ort_threads)
    from audio_telemetry.eval.asr import WhisperASR
    from audio_telemetry.processors.dnsmos import get_default_scorer

    _W["asr"] = WhisperASR(asr_model, threads=asr_threads, device=device)
    _W["dnsmos"] = get_default_scorer()


def _features(report) -> dict:  # noqa: ANN001
    d = report.dnsmos
    return {
        "snr_db": report.snr_db,
        "noise_floor_dbfs": report.noise_floor_dbfs,
        "bandwidth_hz": report.effective_bandwidth_hz,
        "noise_variability_db": report.noise_variability_db,
        "noise_flatness": report.noise_flatness,
        "active_ratio": report.silence.active_ratio,
        "crest_db": report.crest_factor_db,
        "dnsmos_sig": d.sig if d else None,
        "dnsmos_bak": d.bak if d else None,
        "dnsmos_ovrl": d.ovrl if d else None,
    }


def blend(dry, wet, w: float):  # noqa: ANN001, ANN201
    """``w·wet + (1−w)·dry`` at 16 kHz (enhancers are delay-compensated, so aligned)."""
    import numpy as np

    from audio_telemetry.core.audio import AudioSignal

    a, b = dry.standardize(16_000).samples, wet.standardize(16_000).samples
    n = min(a.size, b.size)
    return AudioSignal(np.clip(w * b[:n] + (1 - w) * a[:n], -1, 1), 16_000)


def run_unit(
    utt: dict, cond: dict, enhancers: list[str], blends: list[float] | None = None
) -> list[dict]:
    import soundfile as sf

    from audio_telemetry.core.audio import AudioSignal
    from audio_telemetry.eval import mixing
    from audio_telemetry.eval.wer import word_errors
    from audio_telemetry.processors import diagnostics as dx
    from audio_telemetry.processors.enhancer import run_enhancer

    clean, sr = sf.read(utt["path"], dtype="float32")
    x = clean
    if cond["noise"]:
        seed = zlib.crc32(f"{utt['id']}|{cond['id']}".encode())
        x = mixing.mix(clean, mixing.noise_segment(cond["noise"], clean.size, seed), cond["snr"])
    noisy = mixing.telephony(x) if cond["channel"] == "tel" else AudioSignal(x, sr)
    pre = dx.analyze(noisy.standardize(16_000), _W["dnsmos"])
    feats = _features(pre)

    jobs = []  # (row name, signal, enhancement ms)
    for enh in enhancers:
        t0 = time.perf_counter()
        sig = noisy if enh == "none" else run_enhancer(enh, noisy)[0]
        enh_ms = (time.perf_counter() - t0) * 1000
        if blends is None:
            jobs.append((enh, sig, enh_ms))
        elif enh != "none":
            jobs += [(f"{enh}@{w:g}", blend(noisy, sig, w), enh_ms) for w in blends]

    rows = []
    for enh, sig, enh_ms in jobs:
        hyp = _W["asr"].transcribe(sig)
        we = word_errors(utt["text"], hyp)
        post = _W["dnsmos"].score(sig) if (_W["dnsmos"] and enh != "none") else None
        rows.append({
            "utt": utt["id"], "speaker": utt["speaker"], "duration_s": utt["duration_s"],
            "cond": cond["id"], "noise": cond["noise"] or "clean", "snr": cond["snr"],
            "channel": cond["channel"], "enhancer": enh, "asr": _W["asr"].name,
            "ref_words": we.ref_words, "sub": we.sub, "del": we.dele, "ins": we.ins,
            "errors": we.errors, "hyp": hyp, "enh_ms": round(enh_ms, 1),
            "post_dnsmos_ovrl": post.ovrl if post else feats["dnsmos_ovrl"],
            "post_dnsmos_sig": post.sig if post else feats["dnsmos_sig"],
            **{f"f_{k}": v for k, v in feats.items()},
        })  # fmt: skip
    return rows


# -------------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", default="base.en")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--asr-threads", type=int, default=4)
    ap.add_argument("--ort-threads", type=int, default=2)
    ap.add_argument("--enhancers", default="none,gtcrn,rnnoise,deepfilternet3")
    ap.add_argument("--quick", action="store_true", help="SNR 5/10 only (fewer conditions)")
    ap.add_argument("--blend", default=None, help="wet fractions, e.g. 0.25,0.5")
    ap.add_argument("--device", default="cpu", help="cpu | mps (Apple GPU) | cuda")
    args = ap.parse_args()

    from audio_telemetry.eval.corpus import load_subset
    from audio_telemetry.processors.enhancer import available_enhancers

    avail = available_enhancers()
    enhancers = [e for e in args.enhancers.split(",") if e == "none" or avail[e]["available"]]
    utts = [
        {"id": u.id, "speaker": u.speaker, "path": str(u.path), "text": u.text,
         "duration_s": round(u.duration_s, 3)}
        for u in load_subset(n=args.n)
    ]  # fmt: skip
    conds = conditions(args.quick)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blends = [float(w) for w in args.blend.split(",")] if args.blend else None
    out = OUT_DIR / f"{args.asr}{'.blend' if blends else ''}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["utt"], r["cond"]))
    units = [(u, c) for u in utts for c in conds if (u["id"], c["id"]) not in done]
    total = len(utts) * len(conds)
    print(f"{len(utts)} utterances × {len(conds)} conditions × {len(enhancers)} enhancers "
          f"({len(units)}/{total} units to run) → {out}", flush=True)  # fmt: skip

    t0 = time.perf_counter()
    init = (args.asr, args.asr_threads, args.ort_threads, args.device)
    if args.device == "mps":
        # CTranslate2's (experimental) Metal backend returns garbage after the first decode
        # inside a spawned worker process, so the Apple GPU path runs in this process.
        if args.workers != 1:
            print("  --device mps runs in-process (workers ignored)", flush=True)
        _init(*init)
        results = (run_unit(u, c, enhancers, blends) for u, c in units)
        _drain(results, len(units), out, t0)
        return
    ctx = get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_init,
                             initargs=init) as pool:  # fmt: skip
        futs = [pool.submit(run_unit, u, c, enhancers, blends) for u, c in units]
        _drain((f.result() for f in as_completed(futs)), len(futs), out, t0)


def _drain(results, n: int, out: Path, t0: float) -> None:  # noqa: ANN001
    with out.open("a") as fh:
        for i, rows in enumerate(results, 1):
            for row in rows:
                fh.write(json.dumps(row) + "\n")
            fh.flush()
            if i % 20 == 0 or i == n:
                el = time.perf_counter() - t0
                eta = el / i * (n - i)
                print(f"  {i}/{n} units · {el / 60:.1f} min elapsed · "
                      f"ETA {eta / 60:.1f} min", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
