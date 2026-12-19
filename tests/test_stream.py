import numpy as np
import pytest

from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.processors.enhancer import available_enhancers, get_enhancer
from audio_telemetry.processors.vad import (
    OnlineSegmenter,
    SileroVADStream,
    probabilities_to_segments,
)
from audio_telemetry.schemas import StreamConfig
from audio_telemetry.stream import StreamError, StreamSession, decode_payload, encode_payload

pytestmark = pytest.mark.models


def _run(session: StreamSession, x: np.ndarray, chunk: int, encoding: str):
    audio, msgs = [], []
    for i in range(0, x.size, chunk):
        for kind, ev in session.push(encode_payload(x[i : i + chunk], encoding)):
            (audio if kind == "audio" else msgs).append(ev)
    res = session.finish()
    out = [decode_payload(a, encoding) for a in audio]
    if res.tail_audio:
        out.append(decode_payload(res.tail_audio, encoding))
    return np.concatenate(out), msgs, res


@pytest.fixture(scope="module")
def speech48k(speech_real) -> np.ndarray:
    return speech_real.resample(48_000).samples[: 6 * 48_000]


def test_stream_output_equals_enhancer_stream(speech48k):
    if not available_enhancers()["rnnoise"]["available"]:
        pytest.skip("rnnoise unavailable")
    cfg = StreamConfig(sample_rate=48_000, encoding="pcm_f32le", enhancer="rnnoise", mel=False)
    out, _, _ = _run(StreamSession(cfg), speech48k, 960, "pcm_f32le")
    ref_stream = get_enhancer("rnnoise").stream()
    ref = np.concatenate([ref_stream.process(speech48k), ref_stream.flush()])
    n = min(out.size, ref.size)
    np.testing.assert_allclose(out[:n], ref[:n], atol=1e-6)  # websocket path == raw model
    assert out.size >= speech48k.size


@pytest.mark.parametrize("encoding,rate", [("pcm_mulaw", 8_000), ("pcm_alaw", 8_000),
                                           ("pcm_s16le", 16_000)])  # fmt: skip
def test_telephony_encodings_roundtrip(speech_real, encoding, rate):
    x = speech_real.resample(rate).samples[: 4 * rate]
    cfg = StreamConfig(sample_rate=rate, encoding=encoding, enhancer="gtcrn")
    out, msgs, res = _run(StreamSession(cfg), x, rate // 50, encoding)
    assert abs(out.size - x.size) < rate * 0.05  # ≤ 50 ms of latency/padding difference
    assert res.summary["sample_rate"] == rate and res.summary["encoding"] == encoding
    assert "quality_delta" in res.summary


def test_telemetry_cadence_and_fields(speech48k):
    cfg = StreamConfig(sample_rate=48_000, enhancer="gtcrn", telemetry_interval_ms=250)
    _, msgs, res = _run(StreamSession(cfg), speech48k, 960, "pcm_s16le")
    tel = [m for m in msgs if m["type"] == "telemetry"]
    assert len(tel) == pytest.approx(6.0 / 0.25, abs=1)  # driven by audio time, not wall time
    t = tel[len(tel) // 2]
    assert {"input", "output", "vad", "latency", "mel_in", "mel_out"} <= set(t)
    # GTCRN's 32 ms STFT + the 48k↔16k FIR resamplers (0.75 ms each way)
    assert t["latency"]["rtf"] < 1.0 and t["latency"]["algorithmic_ms"] == pytest.approx(33.5)
    assert t["latency"]["buffered_ms"] < 5.0
    assert set(t["latency"]["stages_ms"]) >= {"decode", "resample", "enhance", "vad", "metrics"}
    assert t["mel_in"]["n_mels"] == 64 and t["mel_in"]["frames"] >= 20
    assert res.summary["rtf"] < 1.0 and res.summary["vad"]["speech_ratio"] > 0.3


def test_vad_events_alternate(speech48k):
    cfg = StreamConfig(sample_rate=48_000, enhancer="none", mel=False)
    _, msgs, _ = _run(StreamSession(cfg), speech48k, 960, "pcm_s16le")
    events = [m["event"] for m in msgs if m["type"] == "vad"]
    assert events and events[0] == "speech_start"
    assert all(a != b for a, b in zip(events, events[1:], strict=False))  # strictly alternating


def test_online_segmenter_matches_offline(speech_real):
    probs = SileroVADStream().push(speech_real.samples)
    seg = OnlineSegmenter(512 / 16_000)
    events = []
    for i in range(0, probs.size, 7):
        events += seg.push(probs[i : i + 7])
    starts = [e["t_s"] for e in events if e["event"] == "speech_start"]
    offline = probabilities_to_segments(probs, 512 / 16_000, speech_real.duration_s)
    assert len(starts) == len(offline)
    for s, o in zip(starts, offline, strict=True):
        assert abs(s - (o.start_s + 0.03)) < 0.04  # offline adds 30 ms padding


def test_live_switch_drops_no_audio(speech48k):
    s = StreamSession(StreamConfig(sample_rate=48_000, enhancer="rnnoise", mel=False))
    out = []
    half = speech48k.size // 2
    for i in range(0, half, 960):
        out += [e for k, e in s.push(encode_payload(speech48k[i : i + 960], "pcm_s16le"))
                if k == "audio"]  # fmt: skip
    out += [e for k, e in s.reconfigure(enhancer="gtcrn") if k == "audio"]
    for i in range(half, speech48k.size, 960):
        out += [e for k, e in s.push(encode_payload(speech48k[i : i + 960], "pcm_s16le"))
                if k == "audio"]  # fmt: skip
    res = s.finish()
    total = sum(len(b) // 2 for b in out) + len(res.tail_audio) // 2
    assert total >= speech48k.size
    assert res.summary["enhancer_switches"][0]["enhancer"] == "gtcrn"


def test_invalid_backends_rejected(monkeypatch):
    from audio_telemetry.processors.enhancer import DeepFilterNet3Enhancer

    monkeypatch.setattr(DeepFilterNet3Enhancer, "can_stream", classmethod(lambda cls: False))
    with pytest.raises(StreamError, match="offline-only"):
        StreamSession(StreamConfig(enhancer="deepfilternet3"))
    s = StreamSession(StreamConfig(enhancer="none"))
    with pytest.raises(StreamError):
        s.reconfigure(enhancer="bogus")
    assert s.describe()["enhancer"] == "none"  # failed switch leaves state untouched


def test_recording_cap(monkeypatch, speech48k):
    from audio_telemetry.config import get_settings

    monkeypatch.setattr(get_settings(), "max_stream_record_s", 1)
    s = StreamSession(StreamConfig(sample_rate=48_000, enhancer="none", mel=False, vad=False))
    _, _, res = _run(s, speech48k, 4800, "pcm_s16le")
    assert res.summary["recording_truncated"] is True
    assert res.recorded_input is not None and res.recorded_input.duration_s < 1.5
    assert isinstance(res.recorded_input, AudioSignal)


@pytest.mark.parametrize("name", ["rnnoise", "gtcrn"])
def test_live_dry_wet_mix_is_delay_aligned(speech48k, name):
    """out(mix) = mix·out(1) + (1−mix)·raw, with raw delayed by the stream's own lag."""
    if not available_enhancers()[name]["available"]:
        pytest.skip(f"{name} unavailable")
    sr = get_enhancer(name).sample_rate
    x = AudioSignal(speech48k, 48_000).resample(sr).samples * 0.5
    cfg = dict(sample_rate=sr, encoding="pcm_f32le", enhancer=name, mel=False, vad=False)
    wet, _, _ = _run(StreamSession(StreamConfig(**cfg)), x, sr // 50, "pcm_f32le")
    mixed, _, res = _run(StreamSession(StreamConfig(**cfg, enhancer_mix=0.25)), x,
                         sr // 50, "pcm_f32le")  # fmt: skip
    d = get_enhancer(name).stream_delay_samples
    dry = np.concatenate([np.zeros(d, np.float32), x])
    n = min(wet.size, mixed.size, dry.size)
    np.testing.assert_allclose(mixed[:n], 0.25 * wet[:n] + 0.75 * dry[:n], atol=1e-5)
    assert res.summary["enhancer_mix"] == 0.25


def test_live_mix_reconfigure(speech48k):
    s = StreamSession(StreamConfig(sample_rate=48_000, enhancer="rnnoise", mel=False))
    s.push(encode_payload(speech48k[:9600], "pcm_s16le"))
    ack = s.reconfigure(mix=0.5)[-1][1]
    assert ack["enhancer_mix"] == 0.5 and s.switches[-1]["enhancer_mix"] == 0.5
    with pytest.raises(StreamError, match="enhancer_mix"):
        s.reconfigure(mix=0.0)


def test_live_deepfilternet3(speech48k):
    from audio_telemetry.processors.enhancer import DeepFilterNet3Enhancer

    if not DeepFilterNet3Enhancer.can_stream():
        pytest.skip("no DFN3 ONNX export")
    cfg = StreamConfig(sample_rate=48_000, encoding="pcm_f32le", enhancer="deepfilternet3")
    out, msgs, res = _run(StreamSession(cfg), speech48k, 960, "pcm_f32le")
    assert out.size >= speech48k.size and res.summary["enhancer"] == "deepfilternet3"
    d = DeepFilterNet3Enhancer.stream_delay_samples
    n = 48_000 * 2
    lag = int(np.argmax(np.correlate(out[d : d + n], speech48k[:n], "full"))) - (n - 1)
    assert abs(lag) <= 2


@pytest.mark.parametrize("return_audio", [True, False])
def test_switch_discards_old_buffer_accounting(return_audio):
    if not available_enhancers()["gtcrn"]["available"]:
        pytest.skip("GTCRN unavailable")
    cfg = StreamConfig(
        sample_rate=16_000,
        enhancer="gtcrn",
        telemetry_interval_ms=200,
        vad=False,
        mel=False,
        return_audio=return_audio,
        record=False,
    )
    session = StreamSession(cfg)
    session.push(bytes(6400))
    session.reconfigure(enhancer="none")
    event = next(m for kind, m in session.push(bytes(6400)) if kind == "json")
    assert event["latency"]["buffered_ms"] == 0
