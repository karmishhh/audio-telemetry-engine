"""Embedding-based voice gender classifier (linear probe on NeMo TitaNet-small embeddings).

The probe is a standardised logistic regression trained by ``scripts/train_gender_head.py``
on LibriSpeech dev-clean + test-clean (80 speakers, CC BY 4.0), with telephony (8 kHz
G.711) and noisy augmentations, and evaluated speaker-disjoint. Weights are a 192-float
JSON file, so inference is a dot product — the cost is the embedding (~20–40 ms/speaker),
which the sherpa-onnx diarizer already pays for with the same model.

Fused with the F0 prior in :mod:`profiling` via a weighted sum of log-odds.
"""

from __future__ import annotations

import importlib.util
import json
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from audio_telemetry.config import get_settings
from audio_telemetry.core.audio import AudioSignal


def embedding_model_path() -> Path:
    return get_settings().models_dir / "diarization" / "nemo_en_titanet_small.onnx"


def head_path() -> Path:
    return get_settings().models_dir / "gender" / "titanet_gender_head.json"


class SpeakerEmbedder:
    """Thread-safe TitaNet-small embedding extractor (sherpa-onnx)."""

    def __init__(self, model: Path | None = None) -> None:
        import sherpa_onnx as so

        cfg = so.SpeakerEmbeddingExtractorConfig(
            model=str(model or embedding_model_path()), num_threads=get_settings().onnx_threads
        )
        self._ex = so.SpeakerEmbeddingExtractor(cfg)
        self._lock = threading.Lock()
        self.dim = self._ex.dim

    def embed(self, signal: AudioSignal) -> np.ndarray:
        x = signal.standardize(16_000).samples
        with self._lock:
            stream = self._ex.create_stream()
            stream.accept_waveform(sample_rate=16_000, waveform=x)
            stream.input_finished()
            return np.asarray(self._ex.compute(stream), dtype=np.float32)


class GenderHead:
    def __init__(self, params: dict) -> None:
        self.mean = np.asarray(params["mean"], np.float32)
        self.scale = np.asarray(params["scale"], np.float32)
        self.coef = np.asarray(params["coef"], np.float32)
        self.intercept = float(params["intercept"])
        self.meta = params.get("meta", {})

    def logit_female(self, emb: np.ndarray) -> float:
        z = (emb - self.mean) / self.scale
        return float(z @ self.coef + self.intercept)


def available() -> tuple[bool, str]:
    if importlib.util.find_spec("sherpa_onnx") is None:
        return False, "sherpa-onnx not installed"
    for p in (embedding_model_path(), head_path()):
        if not p.exists():
            return False, f"missing {p}"
    return True, ""


@lru_cache(maxsize=1)
def get_embedder() -> SpeakerEmbedder:
    return SpeakerEmbedder()


@lru_cache(maxsize=1)
def get_head() -> GenderHead:
    return GenderHead(json.loads(head_path().read_text()))


def embedding_logit_female(signal: AudioSignal) -> float | None:
    """Log-odds that the voice is female, or None if the classifier isn't installed."""
    if signal.duration_s < 0.5 or not available()[0]:
        return None
    return get_head().logit_female(get_embedder().embed(signal))
