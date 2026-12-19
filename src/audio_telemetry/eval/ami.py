"""AMI meeting corpus (test set, single distant microphone) for the VAD / diarization check.

Audio: the ``sdm`` test split of the Hugging Face ``diarizers-community/ami`` parquet files
(one row per meeting). Reference: pyannote's ``AMI-diarization-setup`` ``only_words``
RTTMs and UEMs, the convention published AMI diarization numbers use. AMI is CC BY 4.0
(Carletta et al., 2006); the setup files are Apache-2.0.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import soundfile as sf

from audio_telemetry.eval.segmentation import HOP_S, SR, near_edges, runs

AMI = Path(__file__).resolve().parents[3] / "data" / "ami"


@dataclass(frozen=True)
class Meeting:
    id: str
    turns: tuple[tuple[float, float, str], ...]  # (start, end, speaker), may overlap
    uem: tuple[float, float]

    @cached_property
    def speakers(self) -> list[str]:
        return sorted({k for _, _, k in self.turns})

    def n_frames(self, duration_s: float) -> int:
        return int(min(duration_s, self.uem[1]) / HOP_S)

    def reference(self, n: int) -> np.ndarray:
        """``speaker × frame`` activity (overlap kept)."""
        ref = np.zeros((len(self.speakers), n), bool)
        for a, b, k in self.turns:
            ref[self.speakers.index(k), round(a / HOP_S) : round(b / HOP_S)] = True
        return ref

    def in_uem(self, n: int) -> np.ndarray:
        out = np.zeros(n, bool)
        out[round(self.uem[0] / HOP_S) : round(self.uem[1] / HOP_S)] = True
        return out

    def vad_reference(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """``(speech, scored)``: anyone speaking; pauses < 0.3 s and ±50 ms of each
        boundary are unscored, as in the synthetic benchmark."""
        speech = self.reference(n).any(axis=0)
        unsure = near_edges(speech, 0.05)
        for s, e in runs(~speech):
            if s > 0 and e < n and (e - s) * HOP_S < 0.3:
                unsure[s:e] = True
        return speech, ~unsure & self.in_uem(n)

    def diar_scored(self, n: int, collar_s: float) -> np.ndarray:
        ref = self.reference(n)
        mask = self.in_uem(n)
        if collar_s:
            mask &= ~np.any([near_edges(row, collar_s) for row in ref], axis=0)
        return mask


def read_rttm(path: Path) -> list[tuple[float, float, str]]:
    out = []
    for line in path.read_text().splitlines():
        f = line.split()
        if f and f[0] == "SPEAKER":
            start, dur = float(f[3]), float(f[4])
            out.append((start, start + dur, f[7]))
    return out


def meetings(root: Path = AMI) -> list[Meeting]:
    out = []
    for rttm in sorted((root / "rttm").glob("*.rttm")):
        mid = rttm.stem
        _, _, a, b = (root / "uem" / f"{mid}.uem").read_text().split()
        out.append(Meeting(mid, tuple(read_rttm(rttm)), (float(a), float(b))))
    if not out:
        raise FileNotFoundError(f"no RTTMs under {root / 'rttm'}")
    return out


def _meeting_id(path: str) -> str:
    return Path(path).name.split(".")[0].split("_")[0]


def prepare(root: Path = AMI) -> list[Path]:
    """Unpack the parquet shards into ``audio/<meeting>.flac`` (lossless for PCM_16)."""
    import pyarrow.parquet as pq

    out_dir = root / "audio"
    out_dir.mkdir(exist_ok=True)
    written = []
    for shard in sorted((root / "parquet").glob("*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=1, columns=["audio"]):
            cell = batch.column("audio").to_pylist()[0]
            mid = _meeting_id(cell["path"] or "")
            dest = out_dir / f"{mid}.flac"
            if dest.exists():
                continue
            info = sf.info(io.BytesIO(cell["bytes"]))
            x, sr = sf.read(io.BytesIO(cell["bytes"]), dtype="float32", always_2d=True)
            if sr != SR:
                raise ValueError(f"{mid}: expected {SR} Hz, got {sr}")
            subtype = "PCM_16" if info.subtype == "PCM_16" else "PCM_24"
            sf.write(dest, x.mean(axis=1), SR, subtype=subtype)
            written.append(dest)
    return written


def load_audio(meeting_id: str, root: Path = AMI) -> np.ndarray:
    x, sr = sf.read(root / "audio" / f"{meeting_id}.flac", dtype="float32")
    if sr != SR:
        raise ValueError(f"{meeting_id}: expected {SR} Hz, got {sr}")
    return x
