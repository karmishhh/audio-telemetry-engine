import numpy as np
import pytest

from audio_telemetry.core.resample import IntegerResampler, StreamResampler

PAIRS = [(8_000, 16_000), (16_000, 8_000), (48_000, 16_000), (16_000, 48_000),
         (8_000, 48_000), (48_000, 8_000)]  # fmt: skip


@pytest.mark.parametrize("src,dst", PAIRS)
def test_low_latency_and_fidelity(src, dst):
    r = StreamResampler(src, dst)
    assert r.kind == "fir" and r.delay_ms <= 1.6  # vs 21–137 ms for soxr HQ streaming
    t = np.arange(src) / src
    x = np.sin(2 * np.pi * 1_000 * t).astype(np.float32)
    ir = IntegerResampler(src, dst)
    y = np.concatenate([ir(x[i : i + src // 50]) for i in range(0, x.size, src // 50)])
    assert y.size == dst
    ref = np.sin(2 * np.pi * 1_000 * (np.arange(y.size) - ir.delay) / dst)
    sl = slice(dst // 4, 3 * dst // 4)
    assert 10 * np.log10(np.sum(ref[sl] ** 2) / np.sum((y[sl] - ref[sl]) ** 2)) > 70


@pytest.mark.parametrize("src,dst", [(16_000, 8_000), (48_000, 16_000)])
def test_downsampling_rejects_aliases(src, dst):
    t = np.arange(src) / src
    x = np.sin(2 * np.pi * 0.575 * dst * t).astype(np.float32)  # 15 % above new Nyquist
    y = IntegerResampler(src, dst)(x)[dst // 4 :]
    assert 20 * np.log10(np.sqrt(np.mean(y**2)) / np.sqrt(0.5)) < -70


def test_chunk_size_invariance_and_empty_chunks():
    x = np.random.default_rng(0).standard_normal(48_000).astype(np.float32)
    whole = IntegerResampler(48_000, 16_000)(x)
    r, out, pos = IntegerResampler(48_000, 16_000), [], 0
    rng = np.random.default_rng(1)
    while pos < x.size:
        n = int(rng.integers(0, 1_500))  # includes zero-length chunks
        out.append(r(x[pos : pos + n]))
        pos += n
    np.testing.assert_allclose(np.concatenate(out), whole, atol=1e-6)


def test_odd_ratio_falls_back_to_soxr():
    r = StreamResampler(44_100, 16_000)
    assert r.kind == "soxr-mq"
    assert StreamResampler(16_000, 16_000).kind == "identity"
