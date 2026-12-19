"""Speaker diarization with a graceful backend fallback chain.

``auto`` resolves to the best backend that can actually run here:

1. **nemo-sortformer** — NVIDIA Sortformer end-to-end diarizer (≤4 speakers). Needs
   ``nemo_toolkit[asr]`` + PyTorch; chosen automatically only when a CUDA GPU is present.
2. **sherpa-onnx** — pyannote-3.0 segmentation (int8 ONNX, 1.5 MB) + NeMo TitaNet-small
   speaker embeddings + agglomerative clustering. CPU-only, no PyTorch.
3. **single** — every VAD speech segment labelled ``SPEAKER_00`` (always available).

All backends return :class:`DiarizationResult` with ``SPEAKER_NN`` labels ordered by first
appearance, so the UI timeline is backend-agnostic.
"""

from __future__ import annotations

import importlib.util
import tempfile
import threading
from abc import ABC, abstractmethod
from functools import cache
from pathlib import Path
from typing import ClassVar

import numpy as np

from audio_telemetry.config import get_settings
from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.core.pipeline import PipelineContext, Stage
from audio_telemetry.schemas import DiarizationResult, SpeakerTurn, SpeechSegment


def _relabel(raw: list[tuple[float, float, object]]) -> list[SpeakerTurn]:
    """Map backend speaker ids → SPEAKER_00.. in order of first appearance."""
    raw = sorted(raw, key=lambda r: r[0])
    mapping: dict[object, str] = {}
    turns = []
    for s, e, spk in raw:
        if spk not in mapping:
            mapping[spk] = f"SPEAKER_{len(mapping):02d}"
        turns.append(SpeakerTurn(start_s=round(s, 3), end_s=round(e, 3), speaker=mapping[spk]))
    return turns


class Diarizer(ABC):
    name: ClassVar[str]

    @classmethod
    @abstractmethod
    def availability(cls) -> tuple[bool, str]: ...

    @abstractmethod
    def diarize(
        self,
        signal: AudioSignal,
        num_speakers: int | None = None,
        vad_segments: list[SpeechSegment] | None = None,
    ) -> DiarizationResult: ...


class SingleSpeakerDiarizer(Diarizer):
    name = "single"

    @classmethod
    def availability(cls) -> tuple[bool, str]:
        return True, ""

    def diarize(self, signal, num_speakers=None, vad_segments=None):  # noqa: ANN001, ANN201
        spans = (
            [(s.start_s, s.end_s) for s in vad_segments]
            if vad_segments
            else [(0.0, signal.duration_s)]
        )
        return DiarizationResult(
            backend=self.name,
            num_speakers=1,
            turns=[SpeakerTurn(start_s=s, end_s=e, speaker="SPEAKER_00") for s, e in spans],
            notes=["Fallback: no diarization model available; all speech is SPEAKER_00."],
        )


def merge_clusters(
    pieces: list[tuple[str, float, np.ndarray]], similarity: float, min_share: float
) -> dict[str, str]:
    """Second clustering pass over whole clusters: ``speaker → merged speaker``.

    ``pieces`` are ``(speaker, seconds, unit embedding)``. A cluster's voice is the
    duration-weighted mean of its pieces. The most similar pair is merged while its cosine
    similarity is at least ``similarity``; after that, clusters holding less than
    ``min_share`` of all speech join their most similar cluster, smallest first. Long
    recordings split one voice over many clusters (AMI: 3-4 speakers → ~120 clusters at a
    0.6 threshold), which no single first-pass threshold fixes without merging real speakers
    in short clips.
    """
    cent: dict[str, np.ndarray] = {}
    dur: dict[str, float] = {}
    for k, d, e in pieces:
        cent[k] = cent.get(k, 0) + d * e
        dur[k] = dur.get(k, 0.0) + d
    groups = {k: [k] for k in cent if dur[k] > 0}
    total = sum(dur.values())
    while len(groups) > 1:
        keys = list(groups)
        unit = np.array([cent[k] / max(np.linalg.norm(cent[k]), 1e-9) for k in keys])
        sim = unit @ unit.T
        np.fill_diagonal(sim, -2.0)
        i, j = np.unravel_index(int(np.argmax(sim)), sim.shape)
        if sim[i, j] < similarity:
            small = [n for n, k in enumerate(keys) if dur[k] < min_share * total]
            if not small:
                break
            i = min(small, key=lambda n: dur[keys[n]])
            j = int(np.argmax(sim[i]))
        a, b = keys[i], keys[j]
        groups[a] += groups.pop(b)
        cent[a] = cent[a] + cent.pop(b)
        dur[a] += dur.pop(b)
    return {m: g for g, members in groups.items() for m in members}


def turn_pieces(turns: list, max_s: float = 6.0, min_s: float = 0.5):  # noqa: ANN201
    """``(speaker, start, end)`` pieces for embedding: turns split to ≤ ``max_s``, scraps
    shorter than ``min_s`` dropped (or absorbed by the previous piece)."""
    for a, b, k in turns:
        t = a
        while b - t >= min_s:
            e = min(b, t + max_s)
            if b - e < min_s:
                e = b
            yield k, t, e
            t = e


class SherpaOnnxDiarizer(Diarizer):
    name = "sherpa-onnx"

    @staticmethod
    def _paths() -> tuple[Path, Path]:
        d = get_settings().models_dir / "diarization"
        return d / "pyannote_segmentation_3_0.int8.onnx", d / "nemo_en_titanet_small.onnx"

    @classmethod
    def availability(cls) -> tuple[bool, str]:
        if importlib.util.find_spec("sherpa_onnx") is None:
            return False, "sherpa-onnx not installed; pip install '.[diar-onnx]'"
        missing = [str(p) for p in cls._paths() if not p.exists()]
        if missing:
            return False, f"missing {missing} (run download_models.py diarization)"
        return True, ""

    def __init__(self) -> None:
        ok, why = self.availability()
        if not ok:
            raise RuntimeError(why)
        import sherpa_onnx

        self._so = sherpa_onnx
        self._lock = threading.Lock()  # sherpa objects are not re-entrant
        self._sd = None
        self._clustering: tuple[int, float] | None = None
        self._extractor = None

    def _config(self, num_clusters: int, threshold: float):  # noqa: ANN202
        so, s = self._so, get_settings()
        seg, emb = self._paths()
        cfg = so.OfflineSpeakerDiarizationConfig(
            segmentation=so.OfflineSpeakerSegmentationModelConfig(
                pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg)),
                num_threads=s.onnx_threads,
            ),
            embedding=so.SpeakerEmbeddingExtractorConfig(
                model=str(emb), num_threads=s.onnx_threads
            ),
            clustering=so.FastClusteringConfig(num_clusters=num_clusters, threshold=threshold),
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
        if not cfg.validate():
            raise RuntimeError("invalid sherpa-onnx diarization config")
        return cfg

    def _engine(self, num_clusters: int, threshold: float):  # noqa: ANN202
        """One engine (models load once); only the clustering is swapped per request,
        which ``set_config`` does in microseconds. Call with ``self._lock`` held."""
        key = (num_clusters, threshold)
        if self._sd is None:
            self._sd = self._so.OfflineSpeakerDiarization(self._config(*key))
        elif key != self._clustering:
            self._sd.set_config(self._config(*key))
        self._clustering = key
        return self._sd

    def _embed(self, x: np.ndarray) -> np.ndarray:
        if self._extractor is None:
            self._extractor = self._so.SpeakerEmbeddingExtractor(
                self._so.SpeakerEmbeddingExtractorConfig(
                    model=str(self._paths()[1]), num_threads=get_settings().onnx_threads
                )
            )
        st = self._extractor.create_stream()
        st.accept_waveform(16_000, x)
        st.input_finished()
        e = np.asarray(self._extractor.compute(st), dtype=np.float64)
        return e / max(float(np.linalg.norm(e)), 1e-9)

    def _merge(self, x: np.ndarray, raw: list, similarity: float, min_share: float) -> list:
        """Re-cluster ``(start, end, speaker)`` turns with whole-cluster embeddings."""
        pieces = [
            (k, e - s, self._embed(x[int(s * 16_000) : int(e * 16_000)]))
            for k, s, e in turn_pieces([(a, b, k) for a, b, k in raw])
        ]
        mapping = merge_clusters(pieces, similarity, min_share)
        return [(a, b, mapping.get(k, k)) for a, b, k in raw]

    def warm(self) -> None:
        with self._lock:
            self._engine(-1, get_settings().diarization_threshold)

    def diarize(  # noqa: ANN201
        self,
        signal,
        num_speakers=None,
        vad_segments=None,
        threshold=None,
        merge=True,  # noqa: ANN001
    ):
        """``threshold`` and ``merge`` override the configured clustering (benchmarks)."""
        s = get_settings()
        x = signal.standardize(16_000).samples
        thr = s.diarization_threshold if threshold is None else threshold
        with self._lock:
            result = self._engine(num_speakers or -1, thr).process(x).sort_by_start_time()
            raw = [(r.start, r.end, r.speaker) for r in result]
            if num_speakers is None and merge:
                sim, share = s.diarization_merge_similarity, s.diarization_min_cluster_share
                raw = self._merge(x, raw, sim, share)
        turns = _relabel(raw)
        notes = []
        if num_speakers is None:
            notes.append("Speaker count estimated; pass num_speakers if known.")
        return DiarizationResult(
            backend=self.name,
            num_speakers=len({t.speaker for t in turns}),
            turns=turns,
            notes=notes,
        )


class NemoSortformerDiarizer(Diarizer):
    """NVIDIA Sortformer via NeMo. Untested on Apple Silicon; intended for the CUDA box."""

    name = "nemo-sortformer"

    @classmethod
    def availability(cls) -> tuple[bool, str]:
        if importlib.util.find_spec("nemo") is None:
            return False, "nemo_toolkit not installed; pip install '.[diar-nemo]'"
        return True, ""

    @staticmethod
    def has_cuda() -> bool:
        if importlib.util.find_spec("torch") is None:
            return False
        import torch

        return bool(torch.cuda.is_available())

    def __init__(self) -> None:
        ok, why = self.availability()
        if not ok:
            raise RuntimeError(why)
        from nemo.collections.asr.models import SortformerEncLabelModel

        self._model = SortformerEncLabelModel.from_pretrained(get_settings().sortformer_model)
        self._model.eval()
        if self.has_cuda():
            self._model = self._model.cuda()
        self._lock = threading.Lock()

    def diarize(self, signal, num_speakers=None, vad_segments=None):  # noqa: ANN001, ANN201
        import soundfile as sf

        x = signal.standardize(16_000).samples
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp, self._lock:
            sf.write(tmp.name, x, 16_000, subtype="PCM_16")
            out = self._model.diarize(audio=[tmp.name], batch_size=1)
        raw = []
        for item in out[0]:  # "start end speaker_k" strings (NeMo 2.x)
            s, e, spk = str(item).split()[:3]
            raw.append((float(s), float(e), spk))
        turns = _relabel(raw)
        notes = ["Sortformer supports at most 4 speakers."]
        if num_speakers:
            notes.append("num_speakers hint is ignored by Sortformer (end-to-end model).")
        return DiarizationResult(
            backend=self.name, num_speakers=len({t.speaker for t in turns}), turns=turns,
            notes=notes,
        )  # fmt: skip


DIARIZERS: dict[str, type[Diarizer]] = {
    "nemo-sortformer": NemoSortformerDiarizer,
    "sherpa-onnx": SherpaOnnxDiarizer,
    "single": SingleSpeakerDiarizer,
}


def available_diarizers() -> dict[str, dict[str, object]]:
    return {
        n: dict(zip(("available", "reason"), c.availability(), strict=True))
        for n, c in DIARIZERS.items()
    }


def resolve(name: str = "auto") -> str:
    if name != "auto":
        return name
    if NemoSortformerDiarizer.availability()[0] and NemoSortformerDiarizer.has_cuda():
        return "nemo-sortformer"
    if SherpaOnnxDiarizer.availability()[0]:
        return "sherpa-onnx"
    return "single"


@cache
def get_diarizer(name: str) -> Diarizer:
    return DIARIZERS[name]()


def run_diarization(
    signal: AudioSignal,
    backend: str = "auto",
    num_speakers: int | None = None,
    vad_segments: list[SpeechSegment] | None = None,
) -> DiarizationResult:
    chosen = resolve(backend)
    notes: list[str] = []
    try:
        diarizer = get_diarizer(chosen)
    except Exception as e:  # noqa: BLE001 - degrade, don't fail the whole request
        notes.append(f"{chosen} unavailable ({e}); fell back to single-speaker.")
        diarizer = get_diarizer("single")
    # Turns are *not* trimmed to VAD speech: on real far-field meetings (AMI) Silero misses
    # ~23 % of speech, and trimming raised DER from 39 % to 49 % at every threshold tried
    # (benchmarks/segmentation_ami.md). ``vad_segments`` only drives the single-speaker
    # fallback.
    result = diarizer.diarize(signal, num_speakers, vad_segments)
    result.notes[:0] = notes
    return result


RAW_AUDIO_NOTE = (
    "Speakers were matched on the un-enhanced audio: enhancement blurs voices together "
    "(benchmarks/segmentation_ami.md)."
)


def pick_source(enhanced: AudioSignal, raw: AudioSignal | None) -> tuple[AudioSignal, bool]:
    """Audio for the diarizer: the raw signal whenever there is one; VAD stays on enhanced.

    Count given: on AMI, enhancing both stages vs only the VAD's input gives DER 54.5 vs
    46.8 % (RNNoise 100 %); synthetic noisy sessions agree. Count estimated, with the
    merge pass: AMI DER 26.2 % on raw vs 37.0 % (RNNoise) / 34.2 % (DFN3); synthetic noisy
    21.3 vs 39.2 / 24.9 %. (At the old 0.6 threshold enhancement helped the estimated count
    by removing noise "speakers"; the merge pass now does that.)
    """
    if raw is not None:
        return raw, True
    return enhanced, False


def speaker_time(result: DiarizationResult) -> dict[str, float]:
    out: dict[str, float] = {}
    for t in result.turns:
        out[t.speaker] = out.get(t.speaker, 0.0) + (t.end_s - t.start_s)
    return {k: round(v, 3) for k, v in out.items()}


def frame_labels(turns: list[SpeakerTurn], duration_s: float, hop_s: float = 0.01) -> np.ndarray:
    """Per-frame speaker index (−1 = none); used for DER-style scoring in tests/benchmarks."""
    labels = np.full(int(np.ceil(duration_s / hop_s)), -1, dtype=np.int16)
    names = sorted({t.speaker for t in turns})
    for t in turns:
        labels[int(t.start_s / hop_s) : int(t.end_s / hop_s)] = names.index(t.speaker)
    return labels


class DiarizationStage(Stage):
    name = "diarization"
    requires = ("signal",)
    provides = ("diarization",)

    def __init__(self, backend: str = "auto", num_speakers: int | None = None, *, enabled=True):
        super().__init__(enabled=enabled)
        self.backend, self.num_speakers = backend, num_speakers

    def prepare(self) -> None:
        try:
            diarizer = get_diarizer(resolve(self.backend))
        except Exception:  # noqa: BLE001 - run_diarization reports the fallback
            return
        if isinstance(diarizer, SherpaOnnxDiarizer):
            diarizer.warm()

    def process(self, ctx: PipelineContext) -> None:
        vad = ctx.get("vad")
        raw = ctx.get("raw_signal") if "enhanced_signal" in ctx else None
        signal, used_raw = pick_source(ctx["signal"], raw)
        result = run_diarization(
            signal, self.backend, self.num_speakers, vad.segments if vad else None
        )
        if used_raw:
            result.notes.append(RAW_AUDIO_NOTE)
        ctx["diarization"] = result
