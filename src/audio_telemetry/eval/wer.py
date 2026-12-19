from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _normalizer():  # noqa: ANN202
    from whisper_normalizer.english import EnglishTextNormalizer

    return EnglishTextNormalizer()


def normalize(text: str) -> str:
    """Whisper's English normaliser (spelling, numbers, punctuation) — the standard for
    comparing Whisper output to LibriSpeech's upper-case, spelled-out references."""
    return _normalizer()(text)


@dataclass(frozen=True)
class WordErrors:
    ref_words: int
    sub: int
    dele: int
    ins: int

    @property
    def errors(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def wer(self) -> float:
        return self.errors / max(self.ref_words, 1)


def word_errors(ref: str, hyp: str) -> WordErrors:
    import jiwer

    r, h = normalize(ref), normalize(hyp)
    if not r.strip():
        return WordErrors(0, 0, 0, len(h.split()))
    if not h.strip():
        return WordErrors(len(r.split()), 0, len(r.split()), 0)
    out = jiwer.process_words(r, h)
    return WordErrors(
        ref_words=out.hits + out.substitutions + out.deletions,
        sub=out.substitutions,
        dele=out.deletions,
        ins=out.insertions,
    )


def corpus_wer(errors: np.ndarray, words: np.ndarray) -> float:
    return float(errors.sum() / max(words.sum(), 1))


def bootstrap_ci(
    errors: np.ndarray, words: np.ndarray, n: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Utterance-level bootstrap CI for corpus WER."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, errors.size, size=(n, errors.size))
    w = errors[idx].sum(axis=1) / np.maximum(words[idx].sum(axis=1), 1)
    return float(np.quantile(w, alpha / 2)), float(np.quantile(w, 1 - alpha / 2))


def paired_delta_ci(
    err_a: np.ndarray, err_b: np.ndarray, words: np.ndarray, n: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """WER(b) − WER(a) with a paired bootstrap CI (same utterances resampled for both)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, words.size, size=(n, words.size))
    tot = np.maximum(words[idx].sum(axis=1), 1)
    d = (err_b[idx].sum(axis=1) - err_a[idx].sum(axis=1)) / tot
    point = (err_b.sum() - err_a.sum()) / max(words.sum(), 1)
    return float(point), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))
