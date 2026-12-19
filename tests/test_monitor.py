"""External HTTP tracks, independent of microphone/WebSocket sessions."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from audio_telemetry.api.monitor import Monitor, ingest, router


@pytest.fixture
def api():
    app = FastAPI()
    app.include_router(router)
    app.state.monitor = Monitor()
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
        queue.put_nowait({"type": "http.disconnect"})
        with pytest.raises(HTTPException, match="Upload interrupted"):
            await task
        assert await anext(feed) == "data: []\n\n"
        assert state.active_streams == 0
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
