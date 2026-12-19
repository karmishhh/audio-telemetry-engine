"""Write synthetic demo/test files (noisy, reverberant, clipped, G.711, raw PCM) to samples/.

python scripts/generate_samples.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from audio_telemetry import synth
from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.processors.codec import export
from audio_telemetry.schemas import EXPORT_PRESETS

OUT = Path(__file__).resolve().parents[1] / "samples"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    clean, mask = synth.speech_like(6.0, 16_000, seed=7)
    noisy = synth.add_noise(clean, 5.0, mask, color="pink")
    variants = {
        "clean_16k": clean,
        "noisy_pink_5db_16k": noisy,
        "reverb_rt60_0.7_16k": synth.add_reverb(clean, 0.7),
        "clipped_16k": AudioSignal(np.clip(clean.samples * 4.0, -1, 1), 16_000),
    }
    for name, sig in variants.items():
        (OUT / f"{name}.wav").write_bytes(export(sig, EXPORT_PRESETS["wav_16k_pcm16"]).data)
    for preset in ("ulaw_8k", "alaw_8k", "raw_16k_s16le", "mp3_16k", "opus_16k", "flac_16k"):
        res = export(noisy, EXPORT_PRESETS[preset])
        (OUT / f"noisy_{preset}.{res.extension}").write_bytes(res.data)
    for p in sorted(OUT.iterdir()):
        print(f"{p.stat().st_size:>9,d}  {p.name}")


if __name__ == "__main__":
    main()
