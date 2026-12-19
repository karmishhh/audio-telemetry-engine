import numpy as np
import pytest

from audio_telemetry import synth
from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.core.pipeline import Pipeline, PipelineConfigError
from audio_telemetry.processors import diagnostics as dx
from audio_telemetry.processors.codec import DecodeStage
from audio_telemetry.processors.enhancer import (
    ENHANCERS,
    EnhanceStage,
    available_enhancers,
    get_enhancer,
    run_enhancer,
)

pytestmark = pytest.mark.models
NAMES = list(ENHANCERS)


def _require(name: str):
    info = available_enhancers()[name]
    if not info["available"]:
        pytest.skip(f"{name}: {info['reason']}")
    return get_enhancer(name)


@pytest.mark.parametrize("name", NAMES)
def test_enhancers_are_time_aligned(speech_real, name):
    enh = _require(name)
    x = speech_real.standardize(enh.sample_rate).samples[: 4 * enh.sample_rate]
    y = enh.enhance(x)
    assert y.shape == x.shape and y.dtype == np.float32
    n = enh.sample_rate * 2
    lag = int(np.argmax(np.correlate(y[:n], x[:n], "full"))) - (n - 1)
    assert abs(lag) <= 2, f"{name} output is shifted by {lag} samples"
    assert np.corrcoef(x, y)[0, 1] > 0.9  # near-transparent on clean speech


@pytest.mark.parametrize("name", NAMES)
def test_enhancers_remove_noise(speech_real, name):
    _require(name)
    clean = speech_real
    mask = np.abs(clean.samples) > 0.01
    noisy = synth.add_noise(clean, 5.0, mask, color="pink", seed=4)
    out, info = run_enhancer(name, noisy)
    enhanced = out.standardize(16_000).samples[: clean.num_frames]
    assert dx.si_sdr(clean.samples, enhanced) > dx.si_sdr(clean.samples, noisy.samples) + 3.0
    assert info.rtf < 1.0 and info.sample_rate == ENHANCERS[name].sample_rate


@pytest.mark.parametrize("name", ["gtcrn", "rnnoise", "deepfilternet3"])
def test_streaming_equals_offline(speech_real, name):
    enh = _require(name)
    if not type(enh).can_stream():
        pytest.skip(f"{name} has no streaming backend here")
    x = speech_real.standardize(enh.sample_rate).samples[: 3 * enh.sample_rate]
    s1 = enh.stream()
    ref = np.concatenate([s1.process(x), s1.flush()])
    s2, outs, pos = enh.stream(), [], 0
    rng = np.random.default_rng(0)
    while pos < x.size:
        n = int(rng.integers(50, 4000))
        outs.append(s2.process(x[pos : pos + n]))
        pos += n
    outs.append(s2.flush())
    got = np.concatenate(outs)
    m = min(ref.size, got.size)
    np.testing.assert_allclose(got[: x.size], ref[: min(m, x.size)], atol=1e-5)


def test_enhancers_cannot_be_stacked():
    with pytest.raises(PipelineConfigError, match="exclusive"):
        Pipeline([DecodeStage(), EnhanceStage("gtcrn"), EnhanceStage("rnnoise")])


def test_none_backend_is_disabled():
    assert not EnhanceStage("none").enabled


def test_unknown_backend():
    with pytest.raises(ValueError):
        get_enhancer("bogus")


def test_telephony_input_upsample_note():
    _require("rnnoise")
    sig = synth.speech_like(1.0, 8_000)[0]
    _, info = run_enhancer("rnnoise", sig)
    assert any("upsampled" in n for n in info.notes)
    assert isinstance(AudioSignal, type)


def test_dry_wet_mix_batch(speech_real):
    from audio_telemetry.core.orchestrator import process
    from audio_telemetry.schemas import PipelineConfig
    from tests.conftest import sf_bytes

    _require("gtcrn")
    mask = np.abs(speech_real.samples) > 0.01
    sig = synth.add_noise(speech_real, 5.0, mask, color="pink", seed=4)
    full, _ = run_enhancer("gtcrn", sig)
    half, info = run_enhancer("gtcrn", sig, mix=0.3)
    raw = sig.standardize(16_000).samples
    np.testing.assert_allclose(half.samples, 0.3 * full.samples + 0.7 * raw, atol=1e-6)
    assert info.mix == 0.3 and "Dry/wet mix 0.3" in info.notes[-1]
    cfg = PipelineConfig(enhancer="gtcrn", enhancer_mix=0.3, dnsmos=False, profiling=False)
    rep = process(sf_bytes(raw, 16_000, "WAV", "PCM_16"), cfg).report
    assert rep.enhancement.mix == 0.3


def test_dfn3_boosts_quiet_input_and_restores_level(speech_real):
    enh = _require("deepfilternet3")
    x = speech_real.standardize(enh.sample_rate).samples[: 4 * enh.sample_rate]
    loud = x * 10 ** ((enh.TARGET_LEVEL_DB - _level(enh, x)) / 20)  # exactly at the target
    assert enh.input_gain(loud) == pytest.approx(1.0, abs=1e-3)
    quiet = loud * 0.1  # 20 dB down, like a far-field meeting
    assert enh.input_gain(quiet) == pytest.approx(10.0, rel=1e-3)
    np.testing.assert_allclose(enh.enhance(quiet), enh.enhance(loud) * 0.1, atol=1e-6)
    assert enh.input_gain(np.zeros(48_000, np.float32)) == pytest.approx(
        10 ** (enh.MAX_BOOST_DB / 20)
    )


def _level(enh, x):
    hop = enh.sample_rate // 100
    n = x.size // hop
    p = np.mean(x[: n * hop].astype(np.float64).reshape(n, hop) ** 2, axis=1)
    return 10 * np.log10(np.percentile(p, 95))


def _dfn3_onnx():
    from audio_telemetry.processors.enhancer import DeepFilterNet3Enhancer

    if not DeepFilterNet3Enhancer.can_stream():
        pytest.skip("no models/enhancers/dfn3_stream.onnx (scripts/export_dfn3_onnx.py)")
    return get_enhancer("deepfilternet3")


def test_dfn3_onnx_matches_pytorch(speech_real):
    """The one-frame ONNX export reproduces the stock PyTorch model."""
    import importlib.util

    from audio_telemetry.processors.enhancer import DeepFilterNet3Enhancer

    onnx = _dfn3_onnx()
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("df") is None:
        pytest.skip("PyTorch reference not installed")
    torch_enh = DeepFilterNet3Enhancer(backend="torch")
    clean = speech_real.standardize(48_000)
    noisy = synth.add_noise(clean, 5.0, np.abs(clean.samples) > 0.01, color="pink", seed=1)
    x = noisy.samples[: 4 * 48_000]
    ref, got = torch_enh.enhance(x), onnx.enhance(x)
    snr = 10 * np.log10(np.sum(ref**2) / np.sum((got - ref) ** 2))
    assert snr > 50, f"ONNX vs PyTorch only {snr:.1f} dB apart"


def test_dfn3_live_boost_restores_level(speech_real):
    """Live, quiet input is boosted for the model and scaled back: the stream's output for
    speech 20 dB down is the loud version's output 20 dB down (once the gain has settled)."""
    enh = _dfn3_onnx()
    x = speech_real.standardize(48_000).samples[: 6 * 48_000]
    x = x * 10 ** ((enh.TARGET_LEVEL_DB - _level(enh, x)) / 20)
    outs = []
    for scale in (1.0, 0.1):
        s = enh.stream()
        outs.append(np.concatenate([s.process(x * scale), s.flush()]))
    tail = slice(3 * 48_000, 6 * 48_000)  # after the 10 dB/s rise has caught up
    loud, quiet = outs[0][tail], outs[1][tail] * 10
    snr = 10 * np.log10(np.sum(loud**2) / np.sum((quiet - loud) ** 2))
    assert snr > 20, f"quiet stream differs from loud by {snr:.1f} dB"
    raw = enh._raw_stream()  # without the boost, DFN3 eats much of the quiet speech
    bare = np.concatenate([raw.process(x * 0.1), raw.flush()])[tail] * 10
    assert np.sum(quiet**2) > 1.2 * np.sum(bare**2)
