"""External HTTP tracks, independent of microphone/WebSocket sessions."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from audio_telemetry.api.jobs import Job, JobStore
from audio_telemetry.api.monitor import Comparison, Monitor, compare, ingest, router
from audio_telemetry.config import get_settings
from audio_telemetry.processors.enhancer import ENHANCERS


@pytest.fixture
def api():
    app = FastAPI()
    app.include_router(router)
    app.state.monitor = Monitor()
    app.state.jobs = JobStore()
    app.state.active_streams = 0
    return app


def test_upload(api):
    with TestClient(api) as client:
        result = client.post(
            "/v1/ingest?source=test&track=left&offset_ms=400",
            headers={"Content-Type": "Audio/L16; rate=8000; channels=1"},
            content=b"\x01\x02" * 8000 + b"\x80\x00",
        )
        assert result.status_code == 200
        assert result.json()["duration_s"] == 8001 / 8000
        assert result.json()["clipped_samples"] == 1
        assert result.json()["offset_ms"] == 400
        assert result.json()["track"] == "left"
        assert not result.json()["recording"]
        assert len(api.state.jobs) == 0
        assert api.state.active_streams == 0
        assert not api.state.monitor.tracks


@pytest.mark.parametrize(
    "media",
    [
        "",
        "audio/wav",
        "audio/L16",
        "audio/L16;rate=12345",
        "audio/L16;rate=8000;channels=2",
        "audio/L16;rate=8000;rate=16000",
    ],
)
def test_bad_format(api, media):
    with TestClient(api) as client:
        assert client.post("/v1/ingest", headers={"content-type": media}).status_code == 415
        assert api.state.active_streams == 0


def test_invalid_upload_releases_slot(api):
    headers = {"Content-Type": "audio/L16;rate=16000"}
    with TestClient(api) as client:
        for payload in (b"", b"x", b"x" * 6401):
            assert client.post("/v1/ingest", headers=headers, content=payload).status_code == 400
        assert not api.state.monitor.tracks
        assert api.state.active_streams == 0
        api.state.active_streams = 1000
        assert client.post("/v1/ingest", headers=headers, content=b"xx").status_code == 503


def test_live_snapshots():
    async def scenario():
        monitor = Monitor()
        state = SimpleNamespace(monitor=monitor, active_streams=0)
        feed = monitor.events()
        assert await anext(feed) == "data: []\n\n"
        queue = asyncio.Queue()
        request = Request(
            {
                "type": "http",
                "app": SimpleNamespace(state=state),
                "headers": [(b"content-type", b"audio/l16;rate=8000")],
            },
            queue.get,
        )
        task = asyncio.create_task(ingest(request, "source", "track", 0))
        # One clipped big-endian sample, split across reads, then two more windows.
        for part in (b"\x7f", b"\xff" + b"\0" * 3198, b"\0" * 6400):
            queue.put_nowait({"type": "http.request", "body": part, "more_body": True})
        while True:
            (snapshot,) = json.loads((await anext(feed)).removeprefix("data: "))
            if snapshot.get("t_s") == 0.6:
                break
        assert snapshot["clipped_samples"] == 1
        assert snapshot["mel"]["frames"] > 0
        assert snapshot["track"] == "track"
        assert snapshot["latency"]["processing_ms"] >= 0
        assert "output" not in snapshot and "mel_out" not in snapshot
        await compare(request, snapshot["session_id"], Comparison(enhancer="none"))
        assert monitor.changes
        queue.put_nowait({"type": "http.disconnect"})
        with pytest.raises(HTTPException, match="Upload interrupted"):
            await task
        assert await anext(feed) == "data: []\n\n"
        assert state.active_streams == 0
        assert not monitor.changes
        await feed.aclose()

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_slow_reader_gets_latest_per_track():
    async def scenario():
        monitor = Monitor()
        feed = monitor.events()
        await anext(feed)
        monitor.update("a", {"n": 1})
        monitor.update("b", {"n": 2})
        monitor.update("a", {"n": 3})
        assert json.loads((await anext(feed))[6:]) == [{"n": 3}, {"n": 2}]
        monitor.update("b", None)
        assert json.loads((await anext(feed))[6:]) == [{"n": 3}]
        await feed.aclose()

    asyncio.run(scenario())


def test_only_publisher_can_enable_recording(api):
    api.state.monitor.update("a", {"session_id": "a"})
    with TestClient(api) as client:
        for payload in [
            {"enhancer": "none", "record": True},
            {"enhancer": "auto"},
            {"enhancer": "none", "enhancer_mix": 1.1},
        ]:
            assert client.put("/v1/monitor/a/comparison", json=payload).status_code == 422
        assert not api.state.monitor.changes
        payload = {"enhancer": "none", "enhancer_mix": 0.5}
        assert client.put("/v1/monitor/missing/comparison", json=payload).status_code == 404
        assert client.put("/v1/monitor/a/comparison", json=payload).status_code == 202
        assert list(api.state.monitor.changes) == ["a"]
        headers = {"content-type": "audio/L16;rate=8000"}
        client.post("/v1/ingest?record=true", headers=headers, content=b"\0" * 3200)
        assert not len(api.state.jobs)


def test_recording_is_explicit_and_private_jobs_are_never_listed(api):
    with TestClient(api) as client:
        api.state.jobs.put(Job("stream", {}, {}))
        api.state.jobs.put(Job("batch", {}, {}))
        path = "/v1/ingest/record?diarization=false&profiling=false&dnsmos=false&track=one"
        headers = {"content-type": "audio/L16;rate=8000"}
        assert client.post(path, headers=headers, content=b"\0" * 3201).status_code == 400
        assert client.get("/v1/monitor/reports").json() == {"processing": [], "reports": []}
        res = client.post(path, headers=headers, content=b"\x01\x00" * 8001)
        assert res.status_code == 202
        assert res.json()["recording"]
        assert api.state.active_streams == 0
        assert not api.state.monitor.processing
        (item,) = client.get("/v1/monitor/reports").json()["reports"]
        assert item["track"] == "one" and item["session_id"] == res.json()["session_id"]
        job = api.state.jobs.get(item["job_id"])
        assert job.signals["original"].samples.size == 8001
        assert job.signals["original"].samples[-1] == 256 / 32768
        assert job.report["quality_pre"] and "enhanced" not in job.signals
        api.state.jobs.delete(item["job_id"])
        assert not client.get("/v1/monitor/reports").json()["reports"]


def test_recording_limit_keeps_monitor_running(api, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_stream_record_s", 1)
    with TestClient(api) as client:
        res = client.post(
            "/v1/ingest/record?diarization=false&profiling=false&dnsmos=false",
            headers={"content-type": "audio/L16;rate=8000"},
            content=b"\0" * 32000,
        )
        (item,) = client.get("/v1/monitor/reports").json()["reports"]
        assert res.json()["duration_s"] == 2
        assert item["truncated"] and item["duration_s"] == 1


@pytest.mark.skipif(not ENHANCERS["gtcrn"].availability()[0], reason="no streaming GTCRN")
def test_switch_on_one_track_only(api):
    async def scenario():
        queues = [asyncio.Queue(), asyncio.Queue()]
        requests = [
            Request(
                {
                    "type": "http",
                    "app": api,
                    "headers": [(b"content-type", b"audio/l16;rate=16000")],
                },
                q.get,
            )
            for q in queues
        ]
        feed = api.state.monitor.events()
        tasks = [
            asyncio.create_task(ingest(request, "call", str(i), 0))
            for i, request in enumerate(requests)
        ]
        for q in queues:
            q.put_nowait({"type": "http.request", "body": b"\x01\0" * 3200, "more_body": True})
        while True:
            tracks = json.loads((await anext(feed))[6:])
            if len(tracks) == 2 and all(t.get("t_s") for t in tracks):
                break
        a, b = sorted(tracks, key=lambda t: t["track"])
        await compare(requests[0], a["session_id"], Comparison(enhancer="gtcrn", enhancer_mix=0.5))
        queues[0].put_nowait({"type": "http.request", "body": b"\0" * 6400, "more_body": True})
        tracks = sorted(json.loads((await anext(feed))[6:]), key=lambda t: t["track"])
        assert tracks[0]["enhancer"] == "gtcrn" and tracks[0]["enhancer_mix"] == 0.5
        assert tracks[0]["mel_out"]["frames"] > 0 and "output" in tracks[0]
        assert tracks[1] == b and b["enhancer"] == "none"
        for q in queues:
            q.put_nowait({"type": "http.request", "body": b"", "more_body": False})
        await asyncio.gather(*tasks)
        await feed.aclose()
        assert not len(api.state.jobs) and not api.state.active_streams

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_zero_recording_limit_only_blocks_recorded_uploads(api, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_stream_record_s", 0)
    with TestClient(api) as client:
        kwargs = {"headers": {"content-type": "audio/L16;rate=8000"}, "content": b"\0" * 3200}
        assert client.post("/v1/ingest/record", **kwargs).status_code == 403
        assert client.post("/v1/ingest", **kwargs).status_code == 200
        assert not api.state.active_streams and not len(api.state.jobs)


def test_monitor_can_skip_history_without_affecting_other_streams():
    from audio_telemetry.schemas import StreamConfig
    from audio_telemetry.stream import StreamSession

    cfg = StreamConfig(enhancer="none", vad=False, record=False, return_audio=False)
    live = StreamSession(cfg)
    monitor = StreamSession(cfg, retain_history=False)
    for session in (live, monitor):
        session.reconfigure(mix=0.5)
        session.reconfigure(mix=1.0)
    assert len(live.finish().summary["enhancer_switches"]) == 2
    assert not monitor.finish().summary["enhancer_switches"]
