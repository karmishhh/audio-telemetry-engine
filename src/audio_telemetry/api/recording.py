"""Common end-of-stream analysis for WebSocket and opted-in HTTP sessions."""

from __future__ import annotations

import asyncio
import time

from starlette.datastructures import State

from audio_telemetry.api import workers
from audio_telemetry.api.jobs import Job
from audio_telemetry.logs import get_logger
from audio_telemetry.stream import SessionResult, StreamSession

log = get_logger(__name__)


async def store_recording(state: State, session: StreamSession, result: SessionResult) -> None:
    summary = result.summary
    cfg = session.cfg
    enhanced_used = session.describe()["enhancer"] != "none" or bool(session.switches)
    if result.recorded_input is not None and (cfg.diarization or cfg.profiling):
        enhanced = enhanced_used and result.recorded_output is not None
        source = result.recorded_output if enhanced else result.recorded_input
        raw = None  # un-enhanced audio for the diarizer (see diarization.pick_source)
        if enhanced and cfg.diarization:
            raw = (result.recorded_input.samples, result.recorded_input.sample_rate)
        t0 = time.perf_counter()
        try:
            extra = await asyncio.get_running_loop().run_in_executor(
                state.batch_pool, workers.analyze_recording, source.samples,
                source.sample_rate, (summary.get("vad") or {}).get("segments", []),
                cfg.diarization, cfg.num_speakers, cfg.profiling, raw,
            )  # fmt: skip
            summary.update(extra)
        except Exception as e:  # noqa: BLE001 - the stream itself succeeded
            log.exception("stream.post_analysis_failed", extra={"session": session.id})
            summary["note"] = f"post-session analysis failed: {e}"
        summary["post_analysis_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    if result.recorded_input is not None:
        signals = {"original": result.recorded_input}
        if result.recorded_output is not None and enhanced_used:
            signals["enhanced"] = result.recorded_output
        job = state.jobs.put(Job("stream", summary, signals, f"stream-{session.id}"))
        summary["job_id"] = job.id
