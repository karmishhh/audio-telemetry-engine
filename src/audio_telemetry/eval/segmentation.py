"""Ground truth and scoring for the VAD / diarization benchmark.

Sessions are concatenations of LibriSpeech utterances, so who speaks when is known by
construction. Speech vs. pause inside an utterance comes from the energy of the *clean*
signal, never from a VAD model (scoring Silero against Silero would be circular).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import soundfile as sf

from audio_telemetry.eval.corpus import LIBRI

SR = 16_000
HOP_S = 0.01
HOP = int(SR * HOP_S)


@dataclass(frozen=True)
class Turn:
    speaker: str
    path: str
    gain: float
    gap_s: float  # digital silence before the turn


@dataclass(frozen=True)
class Session:
    id: str
    turns: tuple[Turn, ...]
    tail_s: float

    @cached_property
    def _parts(self) -> list[tuple[Turn, int, np.ndarray]]:
        out, pos = [], 0
        for t in self.turns:
            x, sr = sf.read(t.path, dtype="float32")
            if sr != SR:
                raise ValueError(f"{t.path}: expected {SR} Hz, got {sr}")
            pos += round(t.gap_s / HOP_S) * HOP  # gaps are whole frames, as are the turns
            x = x[: x.size // HOP * HOP]
            out.append((t, pos, x * t.gain))
            pos += x.size
        return out

    @cached_property
    def speakers(self) -> list[str]:
        return sorted({t.speaker for t in self.turns})

    @cached_property
    def audio(self) -> np.ndarray:
        _, start, x = self._parts[-1]
        out = np.zeros(start + x.size + round(self.tail_s / HOP_S) * HOP, dtype=np.float32)
        for _, pos, part in self._parts:
            out[pos : pos + part.size] = part
        return np.clip(out, -1.0, 1.0)

    @property
    def n_frames(self) -> int:
        return self.audio.size // HOP

    def vad_reference(self, range_db: float = 35.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(speech, scored, gap)`` per 10 ms frame.

        Frames within 50 ms of a boundary and pauses shorter than 300 ms are not scored:
        there is no right answer there. ``gap`` marks the inserted silences, which are
        non-speech whatever the energy threshold.
        """
        n = self.n_frames
        speech, unsure = np.zeros(n, bool), np.zeros(n, bool)
        gap = np.ones(n, bool)
        for _, pos, x in self._parts:
            a = pos // HOP
            active = active_frames(x, range_db)
            speech[a : a + active.size] = active
            gap[a : a + active.size] = False
            for s, e in runs(~active):
                if s > 0 and e < active.size and (e - s) * HOP_S < 0.3:
                    unsure[a + s : a + e] = True
        return speech, ~(unsure | near_edges(speech, 0.05)), gap

    def diar_reference(self) -> tuple[np.ndarray, np.ndarray]:
        """``(speaker × frame, scored)``: pauses < 0.5 s bridged, 0.25 s collar."""
        ref = np.zeros((len(self.speakers), self.n_frames), bool)
        for turn, pos, x in self._parts:
            active = active_frames(x)
            for s, e in runs(~active):
                if s > 0 and e < active.size and (e - s) * HOP_S < 0.5:
                    active[s:e] = True
            a = pos // HOP
            ref[self.speakers.index(turn.speaker), a : a + active.size] = active
        scored = ~np.any([near_edges(row, 0.25) for row in ref], axis=0)
        return ref, scored


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def near_edges(mask: np.ndarray, collar_s: float) -> np.ndarray:
    k = round(collar_s / HOP_S)
    out = np.zeros(mask.size, bool)
    for i in np.flatnonzero(np.diff(mask.astype(np.int8))) + 1:
        out[max(0, i - k) : i + k] = True
    return out


def active_frames(x: np.ndarray, range_db: float = 35.0) -> np.ndarray:
    """Clean-signal speech activity: within ``range_db`` of the utterance's loud frames and
    above its own noise floor, with blips < 50 ms dropped."""
    n = x.size // HOP
    power = np.mean(x[: n * HOP].astype(np.float64).reshape(n, HOP) ** 2, axis=1)
    db = 10 * np.log10(np.convolve(power, np.ones(3) / 3, "same") + 1e-12)
    loud, floor = np.percentile(db, 95), np.percentile(db, 3)
    active = db > max(loud - range_db, min(floor + 6.0, loud - 10.0))
    for s, e in runs(active):
        if (e - s) * HOP_S < 0.05:
            active[s:e] = False
    return active


def build_sessions(subset: str, n: int, turns: int = 8, seed: int = 0) -> list[Session]:
    """``n`` deterministic conversations: 2/3/4 speakers in rotation, no speaker talking
    twice in a row, no utterance reused, ±3 dB level difference between speakers."""
    root = LIBRI / subset
    if not root.exists():
        raise FileNotFoundError(f"{root} missing — run scripts/fetch_eval_data.py")
    rng = np.random.default_rng(seed)
    pool: dict[str, list[str]] = {}
    for spk in sorted(p for p in root.iterdir() if p.is_dir()):
        files = [str(f) for f in sorted(spk.rglob("*.flac")) if 2.0 <= sf.info(f).duration <= 8.0]
        if len(files) >= turns // 2:
            pool[spk.name] = [files[i] for i in rng.permutation(len(files))]

    out, queue = [], []
    for i in range(n):
        k, chosen = 2 + i % 3, []
        while len(chosen) < k:  # cycle through every speaker before repeating one
            if not queue:
                queue = [str(s) for s in rng.permutation(sorted(pool))]
            s = queue.pop(0)
            if s not in chosen and len(pool.get(s, [])) >= turns // 2:
                chosen.append(s)
        gains = {s: 10 ** (rng.uniform(-3, 3) / 20) for s in chosen}
        order: list[str] = []
        while len(order) < turns:
            block = [str(s) for s in rng.permutation(chosen)]
            if order and block[0] == order[-1]:
                block = block[1:] + block[:1]
            order += block
        items = [
            Turn(s, pool[s].pop(0), float(gains[s]), round(float(rng.uniform(0.3, 2.5)), 2))
            for s in order[:turns]
        ]
        out.append(Session(f"{subset}-{i:03d}", tuple(items), tail_s=1.0))
    return out


def segments_to_mask(segments: Sequence, n: int) -> np.ndarray:
    out = np.zeros(n, bool)
    for s in segments:
        out[round(s.start_s / HOP_S) : round(s.end_s / HOP_S)] = True
    return out


def vad_counts(hyp: np.ndarray, speech: np.ndarray, scored: np.ndarray) -> np.ndarray:
    """``[miss, speech frames, false alarm, non-speech frames]``."""
    s, ns = speech & scored, ~speech & scored
    return np.array([(s & ~hyp).sum(), s.sum(), (ns & hyp).sum(), ns.sum()], dtype=float)


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    from scipy.stats import rankdata

    pos = int(labels.sum())
    neg = labels.size - pos
    if not pos or not neg:
        return float("nan")
    return float((rankdata(scores)[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def der_counts(turns: Sequence, ref: np.ndarray, scored: np.ndarray) -> np.ndarray:
    """``[miss, false alarm, confusion, reference speech]`` under the optimal speaker map."""
    from scipy.optimize import linear_sum_assignment

    names = sorted({t.speaker for t in turns})
    hyp = np.zeros((len(names), ref.shape[1]), bool)
    for j, name in enumerate(names):
        hyp[j] = segments_to_mask([t for t in turns if t.speaker == name], ref.shape[1])
    r, h = ref[:, scored].astype(np.int64), hyp[:, scored].astype(np.int64)
    nr, nh = r.sum(axis=0), h.sum(axis=0)
    correct = 0
    if names:
        overlap = r @ h.T
        i, j = linear_sum_assignment(-overlap)
        correct = overlap[i, j].sum()
    return np.array(
        [
            np.maximum(nr - nh, 0).sum(),
            np.maximum(nh - nr, 0).sum(),
            np.minimum(nr, nh).sum() - correct,
            nr.sum(),
        ],
        dtype=float,
    )


def clip_to_speech(turns: Sequence, segments: Sequence) -> list:
    """Turns trimmed to VAD speech (pieces < 0.1 s dropped), as the pipeline did before
    real-meeting results showed it raises DER; kept to score that variant."""
    from audio_telemetry.schemas import SpeakerTurn

    out = []
    for t in turns:
        for s in segments:
            a, b = max(t.start_s, s.start_s), min(t.end_s, s.end_s)
            if b - a >= 0.1:
                out.append(SpeakerTurn(start_s=round(a, 3), end_s=round(b, 3), speaker=t.speaker))
    return out or list(turns)
