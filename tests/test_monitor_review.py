"""Post-call review does not depend on a browser or stored audio."""

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from audio_telemetry.api.monitor import Monitor, router
from audio_telemetry.api.review import History
from audio_telemetry.config import get_settings


def session(sid, source="demo", offset=0):
    return dict(
        session_id=sid,
        source=source,
        track=sid,
        offset_ms=offset,
        sample_rate=8000,
        recording=False,
    )


def observe(history, info, end):
    history.observe(
        info,
        {
            "t_s": end,
            "input": {"rms_dbfs": -25, "noise_floor_dbfs": -41, "snr_db": 16},
            "latency": {"processing_ms": 12},
            "enhancer": "none",
            "enhancer_mix": 1.0,
            "mel": {"data": "never"},
            "audio": "never",
        },
    )


@pytest.mark.parametrize("seconds", [0, 1, 3600])
def test_review_without_viewer_or_recording(monkeypatch, seconds):
    monkeypatch.setattr(get_settings(), "monitor_history_s", seconds)
    app = FastAPI()
    app.include_router(router)
    app.state.active_streams = 0
    app.state.monitor = Monitor()
    path = "/v1/monitor/sessions"
    with TestClient(app) as client:
        for _ in range(2):
            upload = client.post(
                "/v1/ingest?source=test&track=caller",
                content=b"\x7f\xff" * 9600,
                headers={"content-type": "audio/L16;rate=8000"},
            )
            assert upload.status_code == 200
            assert not upload.json()["recording"]
        result = client.get(path)
        assert result.headers["cache-control"] == "no-store"
        calls = result.json()["sessions"]
        if not seconds:
            assert calls == []
            return
        assert len(calls) == 2 and calls[0]["id"] != calls[1]["id"]
        assert calls[0]["truncated"] == (seconds == 1)
        detail = path + "/" + calls[0]["id"]
        saved = client.get(detail)
        assert saved.headers["cache-control"] == "no-store"
        assert "mel" not in saved.text and "audio" not in saved.text
        (track,) = saved.json()["tracks"]
        assert len(track["readings"]) == (5 if seconds == 1 else 6)
        assert track["readings"][0]["clipped"] == 1600
        assert client.delete(detail).status_code == 204
        assert client.get(detail).status_code == 404
        assert len(client.get(path).json()["sessions"]) == 1


def test_group_until_last_track_and_expire():
    async def scenario():
        history = History(3600, 0.1, 1)
        a, b, c = session("a"), session("b", offset=400), session("c", source="other")
        for info in (a, b, c):
            history.start(info)
            observe(history, info, 0.2)
        history.observe(b, {"type": "vad", "event": "speech_start", "t_s": 0.1})
        history.finish(a, False)
        assert not history.completed
        history.finish(b, True)
        call = history.completed["a"]
        assert call.interrupted
        assert call.summary()["labels"] == ["a", "b"]
        assert call.tracks["b"]["events"] == [{"event": "speech_start", "t_s": 0.1}]
        assert call.tracks["b"]["readings"][0]["end"] == 600
        assert "never" not in str(call)
        history.finish(c, True)
        assert list(history.completed) == ["c"]
        await asyncio.sleep(0.15)
        assert not history.completed and not history.active and not history.timers

    asyncio.run(scenario())
