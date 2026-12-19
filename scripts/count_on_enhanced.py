"""Estimated speaker count on raw vs enhanced audio, current clustering defaults.

    python scripts/count_on_enhanced.py      # ≈ 15 min on an M1 Air

Synthetic test set (LibriSpeech test-clean), the 6 conditions of threshold_sweep.py.
Prints DER (no collar), exact-count rate and count bias, clean vs noisy, per front-end.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from segmentation_benchmark import _init, conditions, degrade
from threshold_sweep import CONDS, sessions

from audio_telemetry.eval import segmentation as seg

FRONTS = ("none", "rnnoise", "deepfilternet3")


def unit(s, c):
    from audio_telemetry.core.audio import AudioSignal
    from audio_telemetry.processors.diarization import get_diarizer
    from audio_telemetry.processors.enhancer import run_enhancer

    native = degrade(s, c)
    d = get_diarizer("sherpa-onnx")
    ref, scored = s.diar_reference()
    out = {}
    for f in FRONTS:
        sig = (
            native.standardize(seg.SR)
            if f == "none"
            else run_enhancer(f, native)[0].standardize(seg.SR)
        )
        sig = AudioSignal(sig.samples[: ref.shape[1] * seg.HOP], seg.SR)
        t = d.diarize(sig, None).turns
        out[f] = (seg.der_counts(t, ref, scored), len({x.speaker for x in t}) - len(s.speakers))
    return c["id"], out


if __name__ == "__main__":
    import os

    os.environ["ATE_ONNX_THREADS"] = "1"
    conds = [c for c in conditions() if c["id"] in CONDS]
    jobs = [(s, c) for s in sessions("test") for c in conds]
    tot = {(g, f): [] for g in ("clean", "noisy") for f in FRONTS}
    with ProcessPoolExecutor(3, mp_context=get_context("spawn"), initializer=_init) as pool:
        for i, (cid, out) in enumerate(pool.map(unit, *zip(*jobs, strict=True))):
            g = "noisy" if "@" in cid else "clean"
            for f, v in out.items():
                tot[g, f].append(v)
            if i % 30 == 0:
                print(i, flush=True)
    for (g, f), v in tot.items():
        c = np.sum([x[0] for x in v], axis=0)
        e = np.array([x[1] for x in v])
        der = c[:3].sum() / c[3] * 100
        print(
            f"{g:5} {f:15} DER {der:.1f}  exact {(e == 0).mean() * 100:.0f}%  bias {e.mean():+.2f}"
        )
    sys.stdout.flush()
