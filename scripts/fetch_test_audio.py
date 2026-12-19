"""Fetch real-speech clips for the integration tests into tests/data/ (not committed).

    python scripts/fetch_test_audio.py

* silero_test.wav      — 60 s English speech (silero-vad repo, MIT)
* noisy_snr0.wav       — 10.6 s 0 dB noisy speech, 48 kHz (DeepFilterNet repo, MIT/Apache)
* 0-four-speakers-zh.wav — 57 s, 4 speakers (sherpa-onnx test asset, Apache-2.0)
* female*.wav / male*.wav — macOS `say` TTS voices (generated locally, macOS only)

Tests that need a file skip cleanly when it is absent (e.g. TTS clips on Linux CI).
"""

from __future__ import annotations

import shutil
import subprocess
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "tests" / "data"

DOWNLOADS = {
    "silero_test.wav": "https://github.com/snakers4/silero-vad/raw/master/tests/data/test.wav",
    "noisy_snr0.wav": "https://github.com/Rikorose/DeepFilterNet/raw/main/assets/noisy_snr0.wav",
    "0-four-speakers-zh.wav": "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/0-four-speakers-zh.wav",
}

TTS = {
    "female.wav": ("Samantha", "The quarterly results were stronger than expected, and the "
                   "team will present the details on Monday morning."),
    "male.wav": ("Daniel", "Please hold while I transfer your call to the billing department. "
                 "Your estimated wait time is two minutes."),
    "male2.wav": ("Fred", "Thank you for calling. Can you please confirm the last four digits "
                  "of your account number?"),
    "female2.wav": ("Karen", "Sure, it is four seven one nine. I am calling about a duplicate "
                    "charge on my statement."),
}  # fmt: skip


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, url in DOWNLOADS.items():
        dest = OUT / name
        if not dest.exists():
            print(f"fetch   {name}")
            urllib.request.urlretrieve(url, dest)  # noqa: S310
    if shutil.which("say"):
        for name, (voice, text) in TTS.items():
            dest = OUT / name
            if not dest.exists():
                print(f"say     {name} ({voice})")
                subprocess.run(
                    ["say", "-v", voice, "-o", str(dest), "--data-format=LEI16@16000", text],
                    check=True,
                )
    else:
        print("`say` not available: skipping TTS clips (gender/diarization tests will skip)")
    for p in sorted(OUT.glob("*.wav")):
        print(f"{p.stat().st_size:>10,d}  {p.name}")


if __name__ == "__main__":
    main()
