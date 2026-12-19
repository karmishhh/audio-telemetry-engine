from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

DATA = Path(__file__).resolve().parents[3] / "data"
LIBRI = DATA / "librispeech" / "LibriSpeech"


@dataclass(frozen=True)
class Utterance:
    id: str
    speaker: str
    path: Path
    text: str
    duration_s: float


def load_subset(
    subset: str = "test-clean",
    n: int = 60,
    per_speaker: int = 2,
    min_s: float = 4.0,
    max_s: float = 15.0,
) -> list[Utterance]:
    """Deterministic, speaker-balanced subset: the first ``per_speaker`` utterances of
    each speaker (sorted ids) with duration in ``[min_s, max_s]``, round-robin to ``n``."""
    root = LIBRI / subset
    if not root.exists():
        raise FileNotFoundError(f"{root} missing — run scripts/fetch_eval_data.py")
    by_speaker: dict[str, list[Utterance]] = {}
    for spk_dir in sorted(root.iterdir()):
        picked: list[Utterance] = []
        for trans in sorted(spk_dir.rglob("*.trans.txt")):
            for line in trans.read_text().splitlines():
                uid, text = line.split(" ", 1)
                path = trans.parent / f"{uid}.flac"
                dur = sf.info(path).duration
                if min_s <= dur <= max_s:
                    picked.append(Utterance(uid, spk_dir.name, path, text, dur))
                if len(picked) >= per_speaker:
                    break
            if len(picked) >= per_speaker:
                break
        by_speaker[spk_dir.name] = picked
    out: list[Utterance] = []
    for round_ in range(per_speaker):
        for spk in sorted(by_speaker):
            if round_ < len(by_speaker[spk]) and len(out) < n:
                out.append(by_speaker[spk][round_])
    return out
