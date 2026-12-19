"""Fetch the ONNX weights the engine uses (all CPU-friendly, no PyTorch needed).

    python scripts/download_models.py            # everything
    python scripts/download_models.py dnsmos vad # a subset

Every URL is pinned to a release tag or commit, so the files can't change under the hashes
(Silero replaced ``silero_vad.onnx`` on ``master`` after it was first pinned; we use v6.2).
"""

from __future__ import annotations

import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "models"
DNS = "https://github.com/microsoft/DNS-Challenge/raw/785ab12275d5cf9341c5e946b0eee9f8825ece3b/DNSMOS/DNSMOS"  # noqa: E501
GTCRN = "https://github.com/Xiaobin-Rong/gtcrn/raw/502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73"

MODELS: dict[str, list[tuple[str, str, str]]] = {
    # group: [(relative path, url, sha256)]
    "dnsmos": [
        (
            "dnsmos/sig_bak_ovr.onnx",
            f"{DNS}/sig_bak_ovr.onnx",
            "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd",
        ),
        (
            "dnsmos/model_v8.onnx",  # P.808 overall MOS (Phase 2)
            f"{DNS}/model_v8.onnx",
            "9246480c58567bc6affd4200938e77eef49468c8bc7ed3776d109c07456f6e91",
        ),
    ],
    "vad": [
        (
            "vad/silero_vad.onnx",
            "https://github.com/snakers4/silero-vad/raw/v6.2/src/silero_vad/data/silero_vad.onnx",
            "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
        ),
    ],
    "diarization": [
        (
            # extracted from sherpa-onnx-pyannote-segmentation-3-0.tar.bz2 (see ARCHIVES)
            "diarization/pyannote_segmentation_3_0.int8.onnx",
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/"
            "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
            "d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d",
        ),
        (
            "diarization/nemo_en_titanet_small.onnx",  # also used by the gender probe
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
            "nemo_en_titanet_small.onnx",
            "ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e",
        ),
    ],
    "enhancers": [
        (
            "enhancers/gtcrn_simple.onnx",  # ~48K-param streaming SE model (ONNX backend)
            f"{GTCRN}/stream/onnx_models/gtcrn_simple.onnx",
            "b4718df6228e7bdf1a8a435cf98f838636eb2fd331acabf86ba87c5192ebcb87",
        ),
    ],
}


# url → member to extract (sha256 in MODELS refers to the extracted member)
ARCHIVES = {
    "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2": (
        "sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx"
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(rel: str, url: str, digest: str) -> None:
    dest = ROOT / rel
    if dest.exists() and sha256(dest) == digest:
        print(f"ok      {rel}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"fetch   {rel}")
    urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed https URLs above
    member = ARCHIVES.get(url.rsplit("/", 1)[-1])
    if member:
        with tarfile.open(tmp) as tar:
            data = tar.extractfile(member)
            if data is None:
                raise SystemExit(f"{member} not found in archive")
            extracted = tmp.with_suffix(".member")
            extracted.write_bytes(data.read())
        tmp.unlink()
        tmp = extracted
    got = sha256(tmp)
    if got != digest:
        tmp.unlink()
        raise SystemExit(f"sha256 mismatch for {rel}: expected {digest}, got {got}")
    tmp.replace(dest)


def main(groups: list[str]) -> None:
    for group in groups or list(MODELS):
        if group not in MODELS:
            raise SystemExit(f"unknown group {group!r}; choose from {sorted(MODELS)}")
        for item in MODELS[group]:
            fetch(*item)


if __name__ == "__main__":
    main(sys.argv[1:])
