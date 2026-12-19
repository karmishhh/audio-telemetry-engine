import numpy as np
import pytest

from audio_telemetry import synth
from audio_telemetry.processors import gender as gender_model
from audio_telemetry.processors.profiling import classify_gender, profile, yin
from tests.conftest import load_real


@pytest.mark.parametrize("f0", [80.0, 100.0, 140.0, 210.0, 260.0, 350.0])
def test_yin_tracks_f0(f0):
    track = yin(synth.harmonic(f0, 2.0).samples, 16_000)
    assert np.nanmedian(track.f0_hz) == pytest.approx(f0, rel=0.01)
    assert track.voiced.mean() > 0.95


def test_yin_on_speech_like_contour():
    sig, _ = synth.speech_like(3.0, 16_000, f0=140.0, seed=2)  # ±8 % vibrato contour
    assert np.nanmedian(yin(sig.samples, 16_000).f0_hz) == pytest.approx(140.0, rel=0.1)


def test_yin_rejects_noise():
    noise = np.random.default_rng(0).standard_normal(32_000).astype(np.float32) * 0.1
    assert yin(noise, 16_000).voiced.mean() < 0.05


def test_classify_gender_rules():
    assert classify_gender(110.0, 2.0)[0] == "male"
    assert classify_gender(220.0, 2.0)[0] == "female"
    assert classify_gender(166.0, 2.0)[0] == "unknown"  # overlap band, pitch alone
    assert classify_gender(None, 0.0) == ("unknown", 0.0, "none")
    # a confident embedding resolves the overlap band
    label, conf, method = classify_gender(166.0, 2.0, emb_logit=6.0)
    assert (label, method) == ("female", "embedding+f0") and conf > 0.9


def test_speaking_rate_on_known_syllables():
    sig, mask = synth.speech_like(8.0, 16_000, seed=9)
    edges = np.diff(np.concatenate([[0], mask.view(np.int8), [0]]))
    n_syll = int((edges == 1).sum())
    speech_s = mask.sum() / 16_000
    p = profile(sig, speech_s=speech_s, use_embedding=False)
    assert p.speaking_rate_sps == pytest.approx(n_syll / speech_s, rel=0.25)


@pytest.mark.models
@pytest.mark.parametrize(
    "clip,expected", [("male.wav", "male"), ("male2.wav", "male"), ("female2.wav", "female")]
)
def test_gender_on_real_voices(clip, expected):
    p = profile(load_real(clip))
    assert p.gender == expected and p.gender_method == "f0"  # pitch only by default


@pytest.mark.models
def test_embedding_probe_resolves_overlap_voice():
    """Samantha's median F0 (~168 Hz) is ambiguous by pitch; the opt-in probe settles it."""
    if not gender_model.available()[0]:
        pytest.skip("gender probe not trained (scripts/train_gender_head.py)")
    sig = load_real("female.wav")
    assert profile(sig, use_embedding=False).gender == "unknown"
    assert profile(sig).gender == "unknown"  # default: pitch only
    p = profile(sig, use_embedding=True)
    assert p.gender == "female" and p.gender_method == "embedding+f0"
