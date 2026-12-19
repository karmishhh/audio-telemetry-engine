"""Voice-gender check on AMI: real rooms, far-field mic, many non-native speakers.

    python scripts/gender_ami.py          # ≈ 5 min on an M1 Air; caches cues to data/ami/

AMI speaker ids start with the speaker's gender (F/M): 16 speakers, 8 F / 8 M, in 4 series.
For each (meeting, speaker), stretches where only that speaker talks (reference RTTM, no
overlap, ≥ 1 s) are concatenated into clips of 15 s (a short live recording) and 60 s.
The out-of-domain counterpart to the LibriSpeech CV in scripts/train_gender_head.py.
"""

from __future__ import annotations

import json

import numpy as np

from audio_telemetry.eval import ami
from audio_telemetry.eval.segmentation import runs
from audio_telemetry.processors.profiling import F0_BOUNDARY_HZ

CACHE = ami.AMI / "gender_cues.json"
CLIP_S = (15.0, 60.0)


def solo_spans(m: ami.Meeting, speaker: str) -> list[tuple[float, float]]:
    """Stretches of ``speaker`` with nobody else talking, at least 1 s long."""
    hop = 0.01
    n = int(m.uem[1] / hop)
    ref = m.reference(n)
    solo = ref[m.speakers.index(speaker)] & (ref.sum(axis=0) == 1)
    return [(s * hop, e * hop) for s, e in runs(solo) if (e - s) * hop >= 1.0]


def cues() -> list[dict]:
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    from audio_telemetry.core.audio import AudioSignal
    from audio_telemetry.processors import gender as g
    from audio_telemetry.processors.profiling import yin

    out = []
    for m in ami.meetings():
        x = ami.load_audio(m.id)
        for spk in m.speakers:
            spans = solo_spans(m, spk)
            for clip in CLIP_S:
                parts, got = [], 0.0
                step = max(1, len(spans) // max(1, int(clip / 4)))  # spread over the meeting
                first = spans[::step]
                for a, b in first + [s for s in spans if s not in first]:
                    if got >= clip:
                        break
                    parts.append(x[int(a * ami.SR) : int(b * ami.SR)])
                    got += b - a
                if got < clip * 0.5:
                    continue
                sig = AudioSignal(np.concatenate(parts)[: int(clip * ami.SR)], ami.SR)
                t = yin(sig.samples, ami.SR)
                v = t.f0_hz[t.voiced]
                out.append({
                    "meeting": m.id, "speaker": spk, "truth": spk[0].lower(), "clip_s": clip,
                    "f0": float(np.median(v)) if v.size >= 10 else None,
                    "voiced_s": float(v.size * t.hop_s),
                    "emb_logit": g.embedding_logit_female(sig),
                })  # fmt: skip
        print(m.id, flush=True)
    CACHE.write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    rows = cues()
    print(f"F0 boundary {F0_BOUNDARY_HZ:g} Hz; {len({r['speaker'] for r in rows})} speakers")
    for clip in CLIP_S:
        rs = [r for r in rows if r["clip_s"] == clip]
        for sex in ("m", "f"):
            f0 = np.array([r["f0"] for r in rs if r["truth"] == sex and r["f0"]])
            emb = np.array([r["emb_logit"] for r in rs if r["truth"] == sex])
            print(f"{clip:g}s {sex}: n={len(emb)} F0 median {np.median(f0):.0f} Hz "
                  f"(range {f0.min():.0f}–{f0.max():.0f}); embedding says female in "
                  f"{(emb > 0).mean() * 100:.0f} %")  # fmt: skip


if __name__ == "__main__":
    main()
