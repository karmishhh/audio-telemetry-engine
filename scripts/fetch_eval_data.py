"""Fetch the ASR-benchmark corpora into data/ (not committed).

* LibriSpeech test-clean (speech, references) + dev-clean (babble talkers), CC BY 4.0
* MS-SNSD noise_test clips (Microsoft, MIT): stationary, impulsive and broadband noise

    python scripts/fetch_eval_data.py
"""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data"
LIBRI = "https://www.openslr.org/resources/12/{}.tar.gz"
SNSD = "https://github.com/microsoft/MS-SNSD/raw/master/noise_test/{}.wav"
NOISES = [
    "AirConditioner_1",
    "AirConditioner_2",
    "Typing_1",
    "Typing_2",
    "VacuumCleaner_1",
    "Babble_1",
    "Babble_2",
    "Neighbor_1",
]  # fmt: skip  (names per the repo listing)


def main() -> None:
    libri = ROOT / "librispeech"
    for subset in ("test-clean", "dev-clean"):
        if not (libri / "LibriSpeech" / subset).exists():
            libri.mkdir(parents=True, exist_ok=True)
            tgz = libri / f"{subset}.tar.gz"
            print(f"fetch   LibriSpeech {subset} (~340 MB)")
            urllib.request.urlretrieve(LIBRI.format(subset), tgz)  # noqa: S310
            with tarfile.open(tgz) as t:
                t.extractall(libri, filter="data")
            tgz.unlink()
    noise_dir = ROOT / "noise"
    noise_dir.mkdir(parents=True, exist_ok=True)
    for name in NOISES:
        dest = noise_dir / f"{name}.wav"
        if not dest.exists():
            print(f"fetch   MS-SNSD {name}")
            urllib.request.urlretrieve(SNSD.format(name), dest)  # noqa: S310
    print("ok")


if __name__ == "__main__":
    main()
