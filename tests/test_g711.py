import io

import numpy as np
import soundfile as sf

from audio_telemetry import synth
from audio_telemetry.processors import g711


def _sqnr(ref: np.ndarray, test: np.ndarray) -> float:
    return 10 * np.log10(np.sum(ref**2) / np.sum((ref - test) ** 2))


def test_silence_codes():
    assert g711.mulaw_decode(bytes([0xFF, 0x7F])).tolist() == [0.0, 0.0]
    a = g711.alaw_decode(bytes([0xD5, 0x55]))
    assert a[0] > 0 > a[1] and abs(a[0]) == abs(a[1])


def test_code_roundtrip_is_identity():
    mu_codes = np.array([c for c in range(256) if c != 0x7F], dtype=np.uint8)  # 0x7F = -0
    assert np.array_equal(g711.mulaw_encode(g711.mulaw_decode(mu_codes)), mu_codes)
    a_codes = np.arange(256, dtype=np.uint8)
    assert np.array_equal(g711.alaw_encode(g711.alaw_decode(a_codes)), a_codes)


def test_sqnr_matches_g711_theory():
    # 1013 Hz: incommensurate with fs, so quantisation error behaves like noise (~37-38 dB)
    x = synth.sine(1013, 1.0, 8_000, amp=0.5).samples
    assert _sqnr(x, g711.mulaw_decode(g711.mulaw_encode(x))) > 35
    assert _sqnr(x, g711.alaw_decode(g711.alaw_encode(x))) > 35


def test_bit_exact_against_libsndfile():
    x = synth.speech_like(1.0, 8_000)[0].samples
    for subtype, enc, dec in (
        ("ULAW", g711.mulaw_encode, g711.mulaw_decode),
        ("ALAW", g711.alaw_encode, g711.alaw_decode),
    ):
        buf = io.BytesIO()
        sf.write(buf, x, 8_000, format="RAW", subtype=subtype)
        theirs = np.frombuffer(buf.getvalue(), np.uint8)
        ref, _ = sf.read(
            io.BytesIO(buf.getvalue()),
            samplerate=8_000,
            channels=1,
            format="RAW",
            subtype=subtype,
            dtype="float32",
        )
        np.testing.assert_array_equal(dec(theirs), ref)  # decode tables are exact
        # libsndfile truncates before table lookup; we round. So codes may differ by one
        # quantisation step at boundaries, and our reconstruction error must be no worse.
        ours = enc(x)
        assert np.max(np.abs(dec(ours) - dec(theirs))) <= 1024 / 32768  # ≤ one top-segment step
        assert np.mean(np.abs(dec(ours) - x)) <= np.mean(np.abs(dec(theirs) - x))
