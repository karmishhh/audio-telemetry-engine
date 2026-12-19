import numpy as np
import pytest

from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.core.pipeline import Pipeline
from audio_telemetry.processors.codec import DecodeStage
from audio_telemetry.processors.vad import (
    SileroVADStream,
    VADParams,
    VADStage,
    probabilities_to_segments,
    run_vad,
)

pytestmark = pytest.mark.models


def test_real_speech_is_detected(speech_real):
    r = run_vad(speech_real)
    assert 0.5 < r.speech_ratio < 0.98
    assert len(r.segments) >= 2
    ends = [s.end_s for s in r.segments]
    starts = [s.start_s for s in r.segments]
    assert all(e > s for s, e in zip(starts, ends, strict=True))
    assert all(starts[i + 1] >= ends[i] for i in range(len(starts) - 1))  # non-overlapping
    assert len(r.probabilities) == int(speech_real.num_frames // 512)


def test_noise_is_not_speech(speech_real):
    noise = np.random.default_rng(0).standard_normal(5 * 16_000).astype(np.float32) * 0.05
    assert run_vad(AudioSignal(noise, 16_000)).speech_ratio < 0.05


def test_streaming_matches_offline(speech_real):
    x = speech_real.samples[: 5 * 16_000]
    offline = SileroVADStream().push(x)
    stream, got, pos = SileroVADStream(), [], 0
    rng = np.random.default_rng(1)
    while pos < x.size:  # ragged chunk sizes, like a WebSocket would deliver
        n = int(rng.integers(100, 3000))
        got.append(stream.push(x[pos : pos + n]))
        pos += n
    np.testing.assert_allclose(np.concatenate(got), offline, atol=1e-6)


def test_hysteresis_rules():
    hop = 0.032
    probs = np.array([0.0] * 10 + [0.9] * 20 + [0.0] * 10 + [0.9] * 3 + [0.0] * 10)
    segs = probabilities_to_segments(probs, hop, probs.size * hop, VADParams())
    assert len(segs) == 1  # the 96 ms blip is shorter than min_speech (250 ms)
    assert segs[0].start_s == pytest.approx(10 * hop - 0.03, abs=1e-3)
    # a 64 ms dip (< min_silence 100 ms) does not split the segment
    probs = np.array([0.9] * 20 + [0.0] * 2 + [0.9] * 20)
    assert len(probabilities_to_segments(probs, hop, probs.size * hop)) == 1


def test_stage_strips_dead_air(encoded_inputs, speech_real):
    from audio_telemetry.processors.codec import export
    from audio_telemetry.schemas import EXPORT_PRESETS

    padded = AudioSignal(
        np.concatenate([np.zeros(32_000, np.float32), speech_real.samples]), 16_000
    )
    data = export(padded, EXPORT_PRESETS["wav_16k_pcm16"]).data
    ctx = Pipeline([DecodeStage(), VADStage(strip=True)]).run(raw_bytes=data)
    assert ctx["speech_signal"].duration_s < padded.duration_s - 2.0
