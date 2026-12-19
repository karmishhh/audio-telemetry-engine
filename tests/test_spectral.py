import base64

import numpy as np

from audio_telemetry import synth
from audio_telemetry.processors.spectral import (
    DB_FLOOR,
    MelStream,
    downsample_frames,
    encode_mel,
    log_mel,
    quantize,
    waveform_peaks,
)


def test_fixed_scale_full_scale_sine_near_0db():
    db = log_mel(synth.sine(1000, 1.0, amp=1.0))
    assert -3.0 < db.max() <= 0.5
    assert db.min() >= DB_FLOOR


def test_streaming_mel_equals_offline():
    x = synth.speech_like(2.0)[0]
    stream, out, pos = MelStream(), [], 0
    rng = np.random.default_rng(0)
    while pos < x.num_frames:
        n = int(rng.integers(10, 3000))
        out.append(stream.push(x.samples[pos : pos + n]))
        pos += n
    live = np.concatenate(out)
    np.testing.assert_allclose(live, log_mel(x)[: live.shape[0]], atol=1e-9)


def test_quantize_and_encode_roundtrip():
    db = np.array([[DB_FLOOR, -50.0, 0.0, 10.0]])
    assert quantize(db).tolist() == [[0, 128, 255, 255]]
    payload = encode_mel(db, 0.01)
    raw = np.frombuffer(base64.b64decode(payload["data"]), np.uint8)
    assert payload["frames"] == 1 and payload["n_mels"] == 4 and raw.size == 4


def test_downsample_and_peaks():
    db = np.full((1000, 8), -80.0)
    db[500] = -1.0
    pooled = downsample_frames(db, 100)
    assert pooled.shape == (100, 8) and pooled.max() == -1.0  # max-pool keeps transients
    p = waveform_peaks(synth.sine(100, 1.0, amp=0.5), 200)
    assert p["width"] == 200 and len(p["min"]) == 200
    assert max(p["max"]) <= 0.5 + 1e-4 and min(p["min"]) >= -0.5 - 1e-4
