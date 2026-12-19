"""Batch jobs run in a **process pool**, isolated from the live-streaming event loop.

Why processes, not threads: GTCRN and RNNoise process audio frame-by-frame from Python
(one ONNX / ctypes call per 10–16 ms frame). In threads, a 60 s batch job re-acquires the
GIL thousands of times per second and starves concurrent WebSocket sessions — measured on
an M1 Air, 3 batch jobs pushed 4 live streams' CPU cost from RTF 0.25 → 0.69 and delayed
their end-of-session summaries by ~13 s. Worker processes each warm their own models once
(``_init``) and return plain arrays, which pickle cheaply.
"""

from __future__ import annotations

import contextlib
import os
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context

import numpy as np

from audio_telemetry.config import get_settings
from audio_telemetry.core.audio import AudioSignal

Packed = tuple[np.ndarray, int]


def _init() -> None:
    """Worker start-up: warm the models this worker will use."""
    from audio_telemetry.core.orchestrator import build_pipeline
    from audio_telemetry.schemas import PipelineConfig

    settings = get_settings()
    for name in settings.warmup_enhancers:
        with contextlib.suppress(Exception):  # loaded lazily on first use instead
            build_pipeline(
                PipelineConfig(enhancer=name, diarization=settings.warmup_diarization)
            ).prepare()


def warm() -> int:
    """No-op task used to force each worker to spawn (and run ``_init``) at startup."""
    return os.getpid()


def run_job(
    data: bytes, cfg_json: str, filename: str | None, hints_json: str | None
) -> tuple[dict, dict[str, Packed]]:
    from audio_telemetry.core.orchestrator import process
    from audio_telemetry.schemas import PipelineConfig, RawHints

    cfg = PipelineConfig.model_validate_json(cfg_json)
    hints = RawHints.model_validate_json(hints_json) if hints_json else None
    result = process(data, cfg, filename, hints)
    ctx = result.context
    signals: dict[str, Packed] = {
        "original": (ctx["native_signal"].samples, ctx["native_signal"].sample_rate)
    }
    if ctx.get("enhanced_signal") is not None:
        enh = ctx["enhanced_signal"]
        signals["enhanced"] = (enh.samples, enh.sample_rate)
    return result.report.model_dump(mode="json"), signals


def analyze_recording(
    samples: np.ndarray,
    sr: int,
    segments: list[dict],
    diarization: bool,
    num_speakers: int | None,
    profiling: bool,
    raw: tuple[np.ndarray, int] | None = None,
) -> dict:
    """Post-session diarization + speaker profiling of a live recording (worker process).

    ``samples`` is what the listener heard; ``raw`` is the un-enhanced input, if different.
    """
    from audio_telemetry.processors.diarization import RAW_AUDIO_NOTE, pick_source, run_diarization
    from audio_telemetry.processors.profiling import profile_speakers
    from audio_telemetry.schemas import SpeechSegment

    sig = AudioSignal(samples, sr).standardize(16_000)
    segs = [SpeechSegment(start_s=s["start_s"], end_s=s["end_s"]) for s in segments] or None
    out: dict = {}
    diar = None
    if diarization:
        dry = AudioSignal(*raw).standardize(16_000) if raw is not None else None
        source, used_raw = pick_source(sig, dry)
        diar = run_diarization(source, "auto", num_speakers, segs)
        if used_raw:
            diar.notes.append(RAW_AUDIO_NOTE)
    if diar is not None:
        out["diarization"] = diar.model_dump(mode="json")
    if profiling:
        out["speakers"] = [p.model_dump(mode="json") for p in profile_speakers(sig, segs, diar)]
    return out


def unpack(signals: dict[str, Packed]) -> dict[str, AudioSignal]:
    return {k: AudioSignal(x, sr) for k, (x, sr) in signals.items()}


def make_executor() -> Executor:
    s = get_settings()
    if s.batch_executor == "thread":
        return ThreadPoolExecutor(max_workers=s.max_concurrent_jobs, thread_name_prefix="batch")
    # "spawn" everywhere (macOS default; avoids fork-after-threads issues on Linux too)
    return ProcessPoolExecutor(
        max_workers=s.max_concurrent_jobs, mp_context=get_context("spawn"), initializer=_init
    )
