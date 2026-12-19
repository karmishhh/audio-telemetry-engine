"""Train the TitaNet → voice-gender linear probe on LibriSpeech (runs on a laptop CPU).

    python scripts/download_models.py diarization
    # fetch LibriSpeech dev-clean + test-clean (CC BY 4.0) into data/librispeech/
    python scripts/train_gender_head.py --data data/librispeech/LibriSpeech

Writes ``models/gender/titanet_gender_head.json`` plus speaker-disjoint CV metrics.
Each utterance is embedded three times — clean, telephony (8 kHz G.711 μ-law round trip)
and noisy (pink noise, 5–15 dB) — so the probe stays reliable on call-centre audio.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from audio_telemetry import synth
from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.processors import g711
from audio_telemetry.processors.gender import SpeakerEmbedder, head_path

SUBSETS = ("dev-clean", "test-clean")


def read_speakers(root: Path) -> dict[str, str]:
    out = {}
    for line in (root / "SPEAKERS.TXT").read_text().splitlines():
        if line.startswith(";"):
            continue
        cols = [c.strip() for c in line.split("|")]
        if len(cols) >= 3 and cols[2] in SUBSETS:
            out[cols[0]] = cols[1]  # "M" / "F"
    return out


def telephony(sig: AudioSignal) -> AudioSignal:
    nb = sig.resample(8_000)
    return AudioSignal(g711.mulaw_decode(g711.mulaw_encode(nb.samples)), 8_000).resample(16_000)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/librispeech/LibriSpeech"))
    ap.add_argument("--per-speaker", type=int, default=24)
    ap.add_argument("--max-seconds", type=float, default=8.0)
    args = ap.parse_args()

    genders = read_speakers(args.data)
    embedder = SpeakerEmbedder()
    rng = np.random.default_rng(0)
    X, y, groups, aug = [], [], [], []
    t0 = time.perf_counter()
    for subset in SUBSETS:
        for spk_dir in sorted((args.data / subset).iterdir()):
            spk = spk_dir.name
            if spk not in genders:
                continue
            files = sorted(spk_dir.rglob("*.flac"))
            files = [files[i] for i in rng.permutation(len(files))[: args.per_speaker]]
            for f in files:
                x, sr = sf.read(f, dtype="float32")
                x = x[: int(args.max_seconds * sr)]
                clean = AudioSignal(x, sr)
                variants = {
                    "clean": clean,
                    "telephony": telephony(clean),
                    "noisy": synth.add_noise(
                        clean, float(rng.uniform(5, 15)), seed=int(rng.integers(1e9)),
                        color="pink",
                    ),
                }  # fmt: skip
                for name, v in variants.items():
                    X.append(embedder.embed(v))
                    y.append(1 if genders[spk] == "F" else 0)
                    groups.append(spk)
                    aug.append(name)
        print(f"{subset}: {len(set(groups))} speakers, {len(X)} embeddings "
              f"({time.perf_counter() - t0:.0f}s)")  # fmt: skip

    X, y, groups, aug = np.stack(X), np.asarray(y), np.asarray(groups), np.asarray(aug)

    # ---- speaker-disjoint 5-fold CV ----
    per_aug: dict[str, list[float]] = {a: [] for a in ("clean", "telephony", "noisy")}
    spk_correct = 0
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        scaler = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=0.1, max_iter=2000).fit(scaler.transform(X[tr]), y[tr])
        pred = clf.predict(scaler.transform(X[te]))
        for a in per_aug:
            m = aug[te] == a
            per_aug[a].append(float((pred[m] == y[te][m]).mean()))
        for spk in np.unique(groups[te]):
            m = groups[te] == spk
            spk_correct += int(round(pred[m].mean()) == y[te][m][0])
    n_spk = len(np.unique(groups))
    metrics = {a: round(float(np.mean(v)), 4) for a, v in per_aug.items()}
    metrics["speaker_majority"] = round(spk_correct / n_spk, 4)
    print("speaker-disjoint CV accuracy:", metrics)

    # ---- final fit on everything ----
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.1, max_iter=2000).fit(scaler.transform(X), y)
    out = head_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "mean": scaler.mean_.round(6).tolist(),
        "scale": scaler.scale_.round(6).tolist(),
        "coef": clf.coef_[0].round(6).tolist(),
        "intercept": round(float(clf.intercept_[0]), 6),
        "meta": {
            "embedding": "nemo_en_titanet_small (sherpa-onnx)",
            "data": "LibriSpeech dev-clean + test-clean (CC BY 4.0)",
            "speakers": int(n_spk),
            "female_speakers": int(len({g for g, t in zip(groups, y, strict=True) if t})),
            "embeddings": int(len(X)),
            "augmentations": ["clean", "telephony_mulaw_8k", "pink_noise_5_15db"],
            "cv": "5-fold GroupKFold by speaker",
            "cv_accuracy": metrics,
        },
    }, indent=1))  # fmt: skip
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
