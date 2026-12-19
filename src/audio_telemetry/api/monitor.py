"""One-way HTTP audio uploads and per-track diagnostics for Studio."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from collections.abc import AsyncIterator
from email.message import Message
from typing import Annotated

import numpy as np
from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import State
from starlette.requests import ClientDisconnect

from audio_telemetry.api import review
from audio_telemetry.api.recording import store_recording
from audio_telemetry.config import get_settings
from audio_telemetry.logs import get_logger
from audio_telemetry.processors.enhancer import ENHANCERS, EnhancerUnavailable
from audio_telemetry.processors.vad import default_model_path
from audio_telemetry.schemas import EnhancerName, StreamConfig
from audio_telemetry.stream import StreamError, StreamSession

log = get_logger(__name__)
router = APIRouter(tags=["monitor"])
router.include_router(review.router)
# RFC 4856 §2.1.15, non-RTP registration.
RATES = {"8000", "11025", "16000", "22050", "24000", "32000", "44100", "48000"}
LABEL = r"^[a-zA-Z0-9_.-]+$"


def _sample_rate(content_type: str) -> int:
    message = Message()
    message["content-type"] = content_type
    params = message.get_params()[1:]
    options = dict(params)
    rate = options.get("rate")
    if (
        message.get_content_type() != "audio/l16"
        or len(params) != len(options)
        or options.keys() - {"rate", "channels"}
        or options.get("channels", "1") != "1"
        or rate not in RATES
    ):
        raise HTTPException(415, "Expected mono audio/L16 with a supported rate parameter")
    return int(rate)


class Comparison(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enhancer: EnhancerName
    enhancer_mix: float = Field(1.0, gt=0.0, le=1.0)


class Monitor:
    """Keep just the latest snapshot per active upload. Slow readers skip updates."""

    def __init__(self) -> None:
        cfg = get_settings()
        self.history = review.History(cfg.monitor_history_s, cfg.job_ttl_s, cfg.max_jobs)
        self.tracks: dict[str, dict] = {}
        self.changes: dict[str, Comparison] = {}
        self.processing: dict[str, dict] = {}
        self._changed = asyncio.Event()
        self._encoded: str | None = None

    def update(self, session_id: str, snapshot: dict | None) -> None:
        if snapshot is None:
            self.tracks.pop(session_id, None)
            self.changes.pop(session_id, None)
        else:
            self.tracks[session_id] = snapshot
        self._encoded = None
        self._changed.set()
        self._changed = asyncio.Event()

    async def events(self) -> AsyncIterator[str]:
        while True:
            changed = self._changed
            # All viewers of this revision share one serialization of the spectrograms.
            if self._encoded is None:
                self._encoded = f"data: {json.dumps(list(self.tracks.values()))}\n\n"
            yield self._encoded
            # Coalesce simultaneous updates from different tracks.
            await asyncio.sleep(0.05)
            while not changed.is_set():
                try:
                    await asyncio.wait_for(changed.wait(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"


@router.get("/v1/monitor")
async def monitor(request: Request) -> StreamingResponse:
    """Server-sent events for uploads explicitly published to the monitor."""
    return StreamingResponse(
        request.app.state.monitor.events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.put("/v1/monitor/{session_id}/comparison", status_code=202)
async def compare(request: Request, session_id: str, settings: Comparison) -> dict:
    """Queue the latest setting. Only the upload loop touches the stateful DSP."""
    monitor = request.app.state.monitor
    if session_id not in monitor.tracks:
        raise HTTPException(404, "Track ended")
    if settings.enhancer != "none":
        cls = ENHANCERS.get(settings.enhancer)
        if not cls or not cls.can_stream() or not cls.availability()[0]:
            raise HTTPException(422, "Enhancer unavailable for streaming")
    monitor.changes[session_id] = settings
    return settings.model_dump()


@router.get("/v1/monitor/reports")
async def reports(request: Request) -> dict:
    state = request.app.state
    return {
        "processing": list(state.monitor.processing.values()),
        "reports": state.jobs.monitor_reports(),
    }


async def _report(state: State, session: StreamSession, info: dict) -> None:
    """Run after acknowledging the publisher. Keep the stream slot until done."""
    try:
        result = await run_in_threadpool(session.finish)
        result.summary["monitor"] = info
        await store_recording(state, session, result)
    except Exception:
        log.exception("monitor.report_failed", extra={"session": session.id})
    finally:
        state.monitor.processing.pop(session.id, None)
        state.active_streams -= 1


Label = Annotated[str, Query(max_length=64, pattern=LABEL)]
Offset = Annotated[int, Query(ge=0, le=2**53 - 1)]


@router.post("/v1/ingest")
async def ingest(
    request: Request, source: Label = "external", track: Label = "audio", offset_ms: Offset = 0
) -> dict:
    """Read mono audio/L16 progressively, without recording or returning audio."""
    return await _upload(request, source, track, offset_ms)


@router.post("/v1/ingest/record", status_code=202)
async def record(
    request: Request,
    tasks: BackgroundTasks,
    source: Label = "external",
    track: Label = "audio",
    offset_ms: Offset = 0,
    diarization: bool = True,
    profiling: bool = True,
    dnsmos: bool = True,
) -> dict:
    """Explicitly share a recording and report with all Monitor viewers."""
    return await _upload(request, source, track, offset_ms, tasks, diarization, profiling, dnsmos)


async def _upload(
    request: Request,
    source: str,
    track: str,
    offset_ms: int,
    tasks: BackgroundTasks | None = None,
    diarization: bool = False,
    profiling: bool = False,
    dnsmos: bool = False,
) -> dict:
    rate = _sample_rate(request.headers.get("content-type", ""))
    state = request.app.state
    if state.active_streams >= get_settings().max_streams:
        raise HTTPException(503, "Too many concurrent streams")
    recording = tasks is not None
    if recording and get_settings().max_stream_record_s <= 0:
        raise HTTPException(403, "Stream recording disabled")
    state.active_streams += 1
    processing = False
    completed = False
    session = None
    try:
        config = StreamConfig(
            sample_rate=rate,
            enhancer="none",
            record=recording,
            diarization=diarization,
            profiling=profiling,
            dnsmos=dnsmos,
            return_audio=False,
            vad=default_model_path().exists(),
            telemetry_interval_ms=200,
        )
        session = await run_in_threadpool(StreamSession, config, retain_history=recording)
        info = dict(
            session_id=session.id,
            source=source,
            track=track,
            sample_rate=rate,
            offset_ms=offset_ms,
            recording=recording,
        )
        state.monitor.history.start(info)
        state.monitor.update(session.id, info)
        samples = await _receive(request, session, info)
        completed = True
        if tasks is not None:
            state.monitor.processing[session.id] = info
            tasks.add_task(_report, state, session, info)
            processing = True
        return {**info, "duration_s": samples / rate, "clipped_samples": session.clipped_samples}
    except ClientDisconnect as exc:
        raise HTTPException(400, "Upload interrupted") from exc
    finally:
        if session is not None:
            state.monitor.update(session.id, None)
            state.monitor.history.finish(info, completed)
        if not processing:
            state.active_streams -= 1


async def _windows(request: Request, config: StreamConfig) -> AsyncIterator[np.ndarray]:
    """Reassemble split big-endian samples, yielding regular windows and one short tail."""
    size = config.sample_rate * config.telemetry_interval_ms // 1000 * 2
    pending = b""
    async for chunk in request.stream():
        data = pending + chunk
        end = len(data) // size * size
        for start in range(0, end, size):
            yield np.frombuffer(data, ">i2", count=size // 2, offset=start).astype("<i2")
        pending = data[end:]
    if len(pending) % 2:
        raise HTTPException(400, "Expected complete 16-bit samples")
    if pending:
        yield np.frombuffer(pending, ">i2").astype("<i2")


async def _receive(request: Request, session: StreamSession, info: dict) -> int:
    monitor: Monitor = request.app.state.monitor
    speech: deque[dict] = deque(maxlen=128)
    samples = 0
    limit = get_settings().max_stream_record_s
    error = None
    async for pcm in _windows(request, session.cfg):
        samples += pcm.size
        change = monitor.changes.pop(session.id, None)
        if change:
            try:
                await run_in_threadpool(
                    session.reconfigure, enhancer=change.enhancer, mix=change.enhancer_mix
                )
                error = None
            except (StreamError, EnhancerUnavailable) as exc:
                error = str(exc)
        messages = await run_in_threadpool(session.push, pcm.tobytes())
        for kind, msg in messages:
            if kind != "json":
                continue
            if msg["type"] == "vad":
                speech.append(msg)
                monitor.history.observe(info, msg)
            elif msg["type"] == "telemetry":
                # Keep the onset of an utterance spanning the left edge of the chart.
                while len(speech) >= 2 and speech[1]["t_s"] <= msg["t_s"] - 20:
                    speech.popleft()
                current = session.describe()
                snapshot = {
                    **info,
                    "t_s": msg["t_s"],
                    "input": msg["input"],
                    "mel": msg.get("mel_in"),
                    "vad": msg.get("vad"),
                    "events": list(speech),
                    "clipped_samples": session.clipped_samples,
                    "latency": msg["latency"],
                    "enhancer": current["enhancer"],
                    "enhancer_mix": current["enhancer_mix"],
                    "error": error,
                    "at_limit": session.cfg.record and msg["t_s"] >= limit,
                }
                if current["enhancer"] != "none":
                    snapshot.update(output=msg["output"], mel_out=msg.get("mel_out"))
                monitor.history.observe(info, snapshot)
                monitor.update(session.id, snapshot)
    if not samples:
        raise HTTPException(400, "Expected complete 16-bit samples")
    return samples
