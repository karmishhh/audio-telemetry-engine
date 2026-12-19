"""Optional, in-memory review of completed monitor calls. Never retain audio or spectra."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

router = APIRouter(prefix="/v1/monitor/sessions", tags=["monitor"])
NO_STORE = {"Cache-Control": "no-store"}
# Bound both a long-lived source and the sum of completed sessions, independently
# of how many short tracks a publisher opens under the same label.
MAX_WINDOWS = 36_000
MAX_TRACKS = 64


@dataclass
class Call:
    id: str
    source: str
    started: float = field(default_factory=time.time)
    tracks: dict[str, dict] = field(default_factory=dict)
    active: int = 0
    windows: int = 0
    truncated: bool = False
    interrupted: bool = False
    expires: float = 0

    def summary(self) -> dict:
        tracks = list(self.tracks.values())
        return {
            "id": self.id,
            "source": self.source,
            "started": self.started,
            "expires": self.expires,
            "duration_s": max(t["offset_ms"] / 1000 + t["t_s"] for t in tracks),
            "labels": [t["track"] for t in tracks],
            "truncated": self.truncated,
            "interrupted": self.interrupted,
        }


class History:
    """All changes happen on the monitor event loop, before SSE coalescing."""

    def __init__(self, seconds: int, ttl: int, capacity: int) -> None:
        self.seconds = seconds
        self.ttl = ttl
        self.capacity = capacity
        self.active: dict[str, Call] = {}
        self.completed: dict[str, Call] = {}
        self.timers: dict[str, asyncio.TimerHandle] = {}

    def start(self, info: dict) -> None:
        if not self.seconds:
            return
        sid = info["session_id"]
        call = self.active.setdefault(info["source"], Call(sid, info["source"]))
        call.active += 1
        if len(call.tracks) >= MAX_TRACKS:
            call.truncated = True
            return
        call.tracks[sid] = {
            **{
                k: info[k]
                for k in ("source", "track", "session_id", "offset_ms", "sample_rate", "recording")
            },
            "events": [],
            "readings": [],
            "t_s": 0,
            "vad": None,
        }

    def observe(self, info: dict, msg: dict) -> None:
        if not self.seconds:
            return
        call = self.active[info["source"]]
        track = call.tracks.get(info["session_id"])
        if track is None:
            return
        end = round(msg["t_s"] * 1000) + info["offset_ms"]
        if end > self.seconds * 1000 or call.windows >= MAX_WINDOWS:
            call.truncated = True
            return
        if msg.get("type") == "vad":
            if len(track["events"]) >= 2 * self.seconds * 5:
                call.truncated = True
                return
            track["events"].append({"event": msg["event"], "t_s": msg["t_s"]})
            return
        levels = msg["input"]
        vad = msg.get("vad")
        track["t_s"] = msg["t_s"]
        if vad:
            track["vad"] = {"in_speech": vad["in_speech"], "speech_ratio": vad["speech_ratio"]}
        track["readings"].append(
            {
                "end": end,
                "rms": levels["rms_dbfs"],
                "peak": levels.get("peak_dbfs"),
                "out": msg.get("output", levels)["rms_dbfs"],
                "floor": levels["noise_floor_dbfs"],
                "snr": levels["snr_db"],
                "clipped": levels.get("clipped_samples", 0),
                "vad": vad["max_prob"] if vad else None,
                "processing": msg["latency"]["processing_ms"],
                "enhancer": msg["enhancer"],
                "mix": msg["enhancer_mix"],
            }
        )
        call.windows += 1

    def finish(self, info: dict, completed: bool) -> None:
        if not self.seconds:
            return
        call = self.active[info["source"]]
        call.interrupted |= not completed
        call.active -= 1
        if call.active:
            return
        del self.active[call.source]
        if not call.windows or self.capacity <= 0 or self.ttl <= 0:
            return
        call.tracks = {sid: t for sid, t in call.tracks.items() if t["readings"]}
        call.expires = time.time() + self.ttl
        self.completed[call.id] = call
        self.timers[call.id] = asyncio.get_running_loop().call_later(self.ttl, self.delete, call.id)
        while (
            len(self.completed) > self.capacity
            or sum(c.windows for c in self.completed.values()) > 2 * MAX_WINDOWS
        ):
            self.delete(next(iter(self.completed)))

    def delete(self, key: str) -> None:
        if self.completed.pop(key, None):
            self.timers.pop(key).cancel()


@router.get("")
async def sessions(request: Request) -> JSONResponse:
    history: History = request.app.state.monitor.history
    return JSONResponse(
        {
            "limit_s": history.seconds,
            "ttl_s": history.ttl,
            "sessions": [call.summary() for call in reversed(history.completed.values())],
        },
        headers=NO_STORE,
    )


@router.get("/{key}")
async def review(request: Request, key: str) -> JSONResponse:
    call = request.app.state.monitor.history.completed.get(key)
    if not call:
        raise HTTPException(404, "Session expired or deleted", headers=NO_STORE)
    return JSONResponse({**call.summary(), "tracks": list(call.tracks.values())}, headers=NO_STORE)


@router.delete("/{key}", status_code=204)
async def delete_review(request: Request, key: str) -> None:
    request.app.state.monitor.history.delete(key)
