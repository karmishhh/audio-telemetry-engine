import io
import json

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from audio_telemetry.api.app import app
from audio_telemetry.schemas import EXPORT_PRESETS
from audio_telemetry.stream import encode_payload
from tests.conftest import sf_bytes

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs lifespan: warm-up + readiness
        yield c


@pytest.fixture(scope="module")
def wav_bytes(speech_real) -> bytes:
    return sf_bytes(speech_real.samples[: 5 * 16_000], 16_000, "WAV", "PCM_16")


@pytest.fixture(scope="module")
def job(client, wav_bytes) -> dict:
    cfg = {"enhancer": "gtcrn", "diarization": True, "num_speakers": 1}
    r = client.post("/v1/process", files={"file": ("call.wav", wav_bytes, "audio/wav")},
                    data={"config": json.dumps(cfg)})  # fmt: skip
    assert r.status_code == 200, r.text
    return r.json()


def test_ops_endpoints(client):
    assert client.get("/healthz").json()["status"] == "ok"
    ready = client.get("/readyz")
    assert ready.status_code == 200 and ready.json()["ready"]
    caps = client.get("/v1/capabilities").json()
    assert caps["enhancers"]["gtcrn"]["available"] and "ulaw_8k" in caps["export_presets"]
    assert "X-Request-ID" in client.get("/healthz").headers


def test_process_report(job):
    rep = job["report"]
    assert rep["codec"]["badge"].startswith("PCM S16LE | 16000Hz")
    assert rep["enhancement"]["backend"] == "gtcrn"
    assert rep["telemetry"]["setup_ms"] < 50  # models were warmed at startup
    assert set(job["links"]) == {"report", "visuals", "original", "enhanced", "speech"}


@pytest.mark.parametrize("preset", list(EXPORT_PRESETS))
def test_download_every_preset(client, job, preset):
    r = client.get(f"/v1/jobs/{job['job_id']}/audio/enhanced", params={"preset": preset})
    assert r.status_code == 200 and len(r.content) > 1_000
    assert "attachment" in r.headers["content-disposition"]
    assert r.headers["x-sample-rate"] == str(
        48_000 if preset == "opus_48k" else EXPORT_PRESETS[preset].sample_rate
    )


def test_speech_variant_is_shorter(client, job):
    full = client.get(f"/v1/jobs/{job['job_id']}/audio/enhanced").content
    speech = client.get(f"/v1/jobs/{job['job_id']}/audio/speech").content
    assert len(speech) < len(full)


def test_visuals(client, job):
    v = client.get(f"/v1/jobs/{job['job_id']}/visuals", params={"width": 400}).json()
    assert set(v["mel"]) == {"original", "enhanced"}
    assert len(v["waveform"]["original"]["min"]) == 400
    assert v["vad"] and v["diarization"] and v["speakers"]


def test_probe_and_transcode(client, wav_bytes):
    p = client.post("/v1/probe", files={"file": ("leg.ulaw", b"\xff\x7f" * 4000)}).json()
    assert p["codec"] == "pcm_mulaw" and p["sample_rate_assumed"]
    r = client.post("/v1/transcode", files={"file": ("in.wav", wav_bytes)},
                    data={"preset": "wav_alaw_8k"})  # fmt: skip
    assert r.status_code == 200
    info = sf.info(io.BytesIO(r.content))
    assert info.subtype == "ALAW" and info.samplerate == 8_000


def test_error_paths(client, wav_bytes, monkeypatch):
    assert client.post("/v1/process", files={"file": ("x.wav", b"")}).status_code == 422
    bad = client.post("/v1/process", files={"file": ("x.wav", wav_bytes)},
                      data={"config": '{"enhancer": "nope"}'})  # fmt: skip
    assert bad.status_code == 422
    assert client.get("/v1/jobs/doesnotexist").status_code == 404
    assert client.get("/v1/jobs/x/audio/enhanced", params={"preset": "zzz"}).status_code == 422
    from audio_telemetry.config import get_settings

    monkeypatch.setattr(get_settings(), "max_upload_mb", 0)
    assert client.post("/v1/probe", files={"file": ("x.wav", wav_bytes)}).status_code == 413


def test_no_enhancer_job_has_no_enhanced_audio(client, wav_bytes):
    r = client.post("/v1/process", files={"file": ("x.wav", wav_bytes)},
                    data={"config": '{"enhancer": "none", "dnsmos": false}'}).json()  # fmt: skip
    assert client.get(f"/v1/jobs/{r['job_id']}/audio/enhanced").status_code == 404
    assert client.delete(f"/v1/jobs/{r['job_id']}").status_code == 204
    assert client.get(f"/v1/jobs/{r['job_id']}").status_code == 404


def _drain(ws) -> tuple[list[dict], int]:
    msgs, samples = [], 0
    while True:
        m = ws.receive()
        if m.get("bytes"):
            samples += len(m["bytes"]) // 2
        elif m.get("text"):
            msgs.append(json.loads(m["text"]))
            if msgs[-1]["type"] in ("summary", "error"):
                return msgs, samples
        elif m["type"] == "websocket.close":
            return msgs, samples


def test_websocket_session(client, speech_real):
    x = speech_real.resample(48_000).samples[: 4 * 48_000]
    with client.websocket_connect("/v1/stream") as ws:
        ws.send_json({"type": "start", "sample_rate": 48_000, "enhancer": "rnnoise"})
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["algorithmic_latency_ms"] == 20.0
        for i in range(0, x.size, 960):
            if i == 960 * 100:
                ws.send_json({"type": "config", "enhancer": "gtcrn"})
                ws.send_json({"type": "ping"})
            ws.send_bytes(encode_payload(x[i : i + 960], "pcm_s16le"))
        ws.send_json({"type": "stop"})
        msgs, samples = _drain(ws)
    kinds = [m["type"] for m in msgs]
    assert {"telemetry", "vad", "config_ack", "pong", "summary"} <= set(kinds)
    assert samples >= x.size
    summary = msgs[-1]
    r = client.get(f"/v1/jobs/{summary['job_id']}/audio/enhanced", params={"preset": "ulaw_8k"})
    assert r.status_code == 200 and len(r.content) == pytest.approx(4 * 8_000, abs=400)


@pytest.mark.parametrize(
    "first,needle",
    [
        ({"type": "start", "enhancer": "deepfilternet3"}, "offline-only"),
        ({"type": "start", "sample_rate": 1}, "sample_rate"),
        ({"type": "hello"}, "start"),
    ],
)
def test_websocket_rejects_bad_start(client, first, needle, monkeypatch):
    from audio_telemetry.processors.enhancer import DeepFilterNet3Enhancer

    monkeypatch.setattr(DeepFilterNet3Enhancer, "can_stream", classmethod(lambda cls: False))
    with client.websocket_connect("/v1/stream") as ws:
        ws.send_json(first)
        msg = ws.receive_json()
    assert msg["type"] == "error" and needle in msg["message"]


def test_websocket_stream_limit(client, monkeypatch):
    from audio_telemetry.config import get_settings

    monkeypatch.setattr(get_settings(), "max_streams", 0)
    with client.websocket_connect("/v1/stream") as ws:
        assert "too many" in ws.receive_json()["message"]
    assert np.isfinite(0.0)


def test_studio_ui_is_served_without_shadowing_api(client):
    from audio_telemetry.config import get_settings

    ui = get_settings().ui_dir
    if not ui or not (ui / "index.html").exists():
        pytest.skip("frontend not built (make ui)")
    page = client.get("/")
    assert page.status_code == 200 and "Audio Telemetry Studio" in page.text
    assert client.get("/worklets/capture.js").status_code == 200  # AudioWorklet module
    assert client.get("/v1/capabilities").headers["content-type"].startswith("application/json")


def test_websocket_post_session_analysis(client, tts_conversation):
    """Live sessions can request diarization + profiling, run on the recording after stop."""
    sig, truth = tts_conversation
    x = sig.samples[: int(truth[1][1] * 16_000)]  # two voices: male2 then female2
    start = {"type": "start", "sample_rate": 16_000, "enhancer": "gtcrn", "mel": False}
    start |= {"diarization": True, "profiling": True, "num_speakers": 2, "dnsmos": False}
    with client.websocket_connect("/v1/stream") as ws:
        ws.send_json(start)
        assert ws.receive_json()["type"] == "ready"
        for i in range(0, x.size, 320):
            ws.send_bytes(encode_payload(x[i : i + 320], "pcm_s16le"))
        ws.send_json({"type": "stop"})
        msgs, _ = _drain(ws)
    assert any(m["type"] == "status" for m in msgs)
    s = msgs[-1]
    assert s["diarization"]["num_speakers"] == 2
    genders = {p["speaker"]: p["gender"] for p in s["speakers"]}
    assert sorted(genders.values()) == ["female", "male"]
    assert s["post_analysis_ms"] > 0
    assert s["quality_pre"]["dnsmos"] is None  # dnsmos: false honoured
    vis = client.get(f"/v1/jobs/{s['job_id']}/visuals").json()
    assert len({t["speaker"] for t in vis["diarization"]}) == 2  # timeline works for streams
