"""One-way, live HTTP audio uploads and a read-only feed for Studio."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from email.message import Message

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from starlette.requests import ClientDisconnect

from audio_telemetry.config import get_settings
from audio_telemetry.processors.vad import default_model_path
from audio_telemetry.schemas import StreamConfig
from audio_telemetry.stream import StreamSession

router = APIRouter(tags=["monitor"])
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


class Monitor:
    """Keep just the latest snapshot per active upload. Slow readers skip updates."""

    def __init__(self) -> None:
        self.tracks: dict[str, dict] = {}
        self._changed = asyncio.Event()

    def update(self, session_id: str, snapshot: dict | None) -> None:
        if snapshot is None:
            self.tracks.pop(session_id, None)
        else:
            self.tracks[session_id] = snapshot
        self._changed.set()
        self._changed = asyncio.Event()

    async def events(self) -> AsyncIterator[str]:
        while True:
            changed = self._changed
            yield f"data: {json.dumps(list(self.tracks.values()))}\n\n"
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


@router.post("/v1/ingest")
async def ingest(
    request: Request,
    source: str = Query("external", max_length=64, pattern=LABEL),
    track: str = Query("audio", max_length=64, pattern=LABEL),
    offset_ms: int = Query(0, ge=0, le=2**53 - 1),
) -> dict:
    """Read mono audio/L16 progressively, without recording or returning audio."""
    rate = _sample_rate(request.headers.get("content-type", ""))
    state = request.app.state
    if state.active_streams >= get_settings().max_streams:
        raise HTTPException(503, "Too many concurrent streams")
    state.active_streams += 1
    session = None
    try:
        config = StreamConfig(
            sample_rate=rate,
            enhancer="none",
            record=False,
            return_audio=False,
            vad=default_model_path().exists(),
            telemetry_interval_ms=200,
        )
        session = await run_in_threadpool(StreamSession, config, retain_vad_history=False)
        info = dict(
            session_id=session.id, source=source, track=track, sample_rate=rate, offset_ms=offset_ms
        )
        state.monitor.update(session.id, info)
        # HTTP chunks can split a sample or contain seconds of audio. Feed regular
        # 200 ms windows, retaining at most one partial window across reads.
        size = rate // 5 * 2
        pending = b""
        total = clipped = 0
        async for chunk in request.stream():
            data = pending + chunk
            end = len(data) // size * size
            for start in range(0, end, size):
                pcm = np.frombuffer(data, ">i2", count=size // 2, offset=start).astype("<i2")
                events = await run_in_threadpool(session.push, pcm.tobytes())
                for kind, msg in events:
                    if kind == "json" and msg["type"] == "telemetry":
                        clipped += msg["input"]["clipped_samples"]
                        state.monitor.update(
                            session.id,
                            {
                                **info,
                                "t_s": msg["t_s"],
                                "input": msg["input"],
                                "mel": msg.get("mel_in"),
                                "vad": msg.get("vad"),
                                "clipped_samples": clipped,
                            },
                        )
            pending = data[end:]
            total += len(chunk)
        if not total or len(pending) % 2:
            raise HTTPException(400, "Expected complete 16-bit samples")
        if pending:
            pcm = np.frombuffer(pending, ">i2").astype("<i2")
            clipped += int(np.count_nonzero(np.abs(pcm.astype(float)) >= 0.999 * 32768))
        return {**info, "duration_s": total / (2 * rate), "clipped_samples": clipped}
    except ClientDisconnect as exc:
        raise HTTPException(400, "Upload interrupted") from exc
    finally:
        if session is not None:
            state.monitor.update(session.id, None)
        state.active_streams -= 1
