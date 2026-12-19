"""``/v1/stream`` — live microphone / SIP-leg streaming over WebSocket.

Protocol (JSON text frames + binary audio frames):

client → server
  ``{"type": "start", ...StreamConfig}``    first message (sample_rate, encoding, enhancer…)
  <binary>                                    raw audio in the declared encoding, any size
  ``{"type": "config", "enhancer": "gtcrn", "vad": true, "enhancer_mix": 0.25}``  live
  ``{"type": "ping"}``                        → ``{"type": "pong"}``
  ``{"type": "stop"}``                        flush, report, close

server → client
  ``{"type": "ready", session_id, enhancer, algorithmic_latency_ms, …}``
  <binary>                                    enhanced audio, same encoding + rate as input
  ``{"type": "telemetry", input, output, vad, latency{stages_ms, rtf, buffered_ms}, mel_in,
  mel_out}``                                  every ``telemetry_interval_ms`` of audio
  ``{"type": "vad", "event": "speech_start" | "speech_end", "t_s"}``
  ``{"type": "status", "message"}``          post-session analysis started (if requested)
  ``{"type": "summary", …, "job_id"}``        then close(1000); the job serves A/B audio,
                                              plus diarization / speakers when requested
  ``{"type": "error", "message"}``            then close(1008 / 1011 / 1013)
"""

from __future__ import annotations

import asyncio
import json
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError

from audio_telemetry.api import workers
from audio_telemetry.api.jobs import Job
from audio_telemetry.config import get_settings
from audio_telemetry.logs import get_logger
from audio_telemetry.processors.enhancer import EnhancerUnavailable
from audio_telemetry.schemas import StreamConfig
from audio_telemetry.stream import StreamError, StreamSession

router = APIRouter(tags=["stream"])
log = get_logger(__name__)

START_TIMEOUT_S = 10.0
POLICY_VIOLATION, TRY_AGAIN_LATER, INTERNAL_ERROR = 1008, 1013, 1011


async def _fail(ws: WebSocket, message: str, code: int = POLICY_VIOLATION) -> None:
    await ws.send_json({"type": "error", "message": message})
    await ws.close(code)


async def _emit(ws: WebSocket, events: list) -> None:
    for kind, payload in events:
        if kind == "audio":
            await ws.send_bytes(payload)
        else:
            await ws.send_json(payload)


@router.websocket("/v1/stream")
async def stream(ws: WebSocket) -> None:
    await ws.accept()
    state = ws.app.state
    if state.active_streams >= get_settings().max_streams:
        await _fail(ws, "too many concurrent streams", TRY_AGAIN_LATER)
        return

    try:
        first = await asyncio.wait_for(ws.receive_json(), START_TIMEOUT_S)
    except (TimeoutError, json.JSONDecodeError, KeyError):
        await _fail(ws, "expected a JSON {'type': 'start', ...} message first")
        return
    except WebSocketDisconnect:
        return
    if not isinstance(first, dict) or first.get("type") != "start":
        await _fail(ws, "first message must have type 'start'")
        return
    try:
        cfg = StreamConfig(**{k: v for k, v in first.items() if k != "type"})
        session = await run_in_threadpool(StreamSession, cfg)
    except ValidationError as e:
        await _fail(ws, json.dumps(e.errors(include_url=False), default=str))
        return
    except (StreamError, EnhancerUnavailable) as e:
        await _fail(ws, str(e))
        return

    # A concurrent HTTP upload or WebSocket may have taken the last slot during setup.
    if state.active_streams >= get_settings().max_streams:
        await _fail(ws, "too many concurrent streams", TRY_AGAIN_LATER)
        return
    state.active_streams += 1
    log.info("stream.start", extra={"session": session.id, **session.describe()})
    client_gone = False
    try:
        await ws.send_json({"type": "ready", **session.describe()})
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                client_gone = True
                break
            if msg.get("bytes"):
                events = await run_in_threadpool(session.push, msg["bytes"])
                await _emit(ws, events)
                continue
            text = msg.get("text")
            if not text:
                continue
            try:
                ctrl = json.loads(text)
            except json.JSONDecodeError:
                await ws.send_json({"type": "error", "message": "invalid JSON control message"})
                continue
            kind = ctrl.get("type")
            if kind == "stop":
                break
            if kind == "ping":
                await ws.send_json({"type": "pong"})
            elif kind == "config":
                try:
                    events = await run_in_threadpool(
                        session.reconfigure,
                        ctrl.get("enhancer"),
                        ctrl.get("vad"),
                        ctrl.get("enhancer_mix"),
                    )
                    await _emit(ws, events)
                except (StreamError, EnhancerUnavailable) as e:
                    await ws.send_json({"type": "error", "message": str(e)})
            else:
                await ws.send_json({"type": "error", "message": f"unknown type {kind!r}"})

        result = await run_in_threadpool(session.finish)
        summary = result.summary
        cfg = session.cfg
        enhanced_used = session.describe()["enhancer"] != "none" or bool(session.switches)
        if result.recorded_input is not None and (cfg.diarization or cfg.profiling):
            if not client_gone:
                await ws.send_json({"type": "status", "message": "analysing recording: "
                                    "diarization / speaker profiling"})  # fmt: skip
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
        log.info("stream.end", extra={"session": session.id, "duration_s":
                                      summary["duration_s"], "rtf": summary["rtf"]})  # fmt: skip
        if not client_gone:
            if result.tail_audio:
                await ws.send_bytes(result.tail_audio)
            await ws.send_json(summary)
            await ws.close(1000)
    except WebSocketDisconnect:
        log.info("stream.disconnect", extra={"session": session.id})
    except Exception as e:  # noqa: BLE001
        log.exception("stream.error", extra={"session": session.id})
        if not client_gone:
            await _fail(ws, f"internal error: {e}", INTERNAL_ERROR)
    finally:
        state.active_streams -= 1
