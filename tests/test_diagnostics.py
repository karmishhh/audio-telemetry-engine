import numpy as np
import pytest

from audio_telemetry import synth
from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.processors import diagnostics as dx
from audio_telemetry.processors.dnsmos import DNSMOSScorer


@pytest.mark.parametrize("color", ["white", "pink"])
@pytest.mark.parametrize("snr", [5.0, 10.0, 20.0, 30.0])
def test_blind_snr_tracks_true_snr(speech16k, snr, color):
    clean, mask = speech16k
    noisy = synth.add_noise(clean, snr, mask, color=color)
    report = dx.analyze(noisy)
    assert report.snr_db == pytest.approx(snr, abs=1.5)
    assert abs(report.dc_offset) < 1e-3


def test_snr_monotonic_in_noise(speech16k):
    clean, mask = speech16k
    values = [dx.analyze(synth.add_noise(clean, s, mask)).snr_db for s in (0, 10, 20)]
    assert values == sorted(values)


def test_intrusive_metrics(speech16k):
    clean, mask = speech16k
    noisy = synth.add_noise(clean, 10.0, mask)
    assert dx.snr_intrusive(clean.samples, noisy.samples) < dx.si_sdr(
        clean.samples, clean.samples * 0.5
    )


def test_clipping_detection(speech16k):
    clean = speech16k[0].samples
    hard = np.clip(clean * 4.0, -1.0, 1.0)
    attenuated = hard * 0.5  # clipped upstream, then gain-staged down
    assert dx.detect_clipping(hard).is_clipped
    assert dx.detect_clipping(attenuated).is_clipped
    assert not dx.detect_clipping(clean).is_clipped
    assert not dx.detect_clipping(synth.sine(50, 1.0, amp=0.9).samples).is_clipped


def test_silence_ratio(speech16k):
    clean, _ = speech16k
    padded = AudioSignal(np.concatenate([clean.samples, np.zeros(4 * 16_000, np.float32)]), 16_000)
    r_clean = dx.analyze(clean).silence
    r_pad = dx.analyze(padded).silence
    expected = (r_clean.silence_ratio * 4 + 4) / 8
    assert r_pad.silence_ratio == pytest.approx(expected, abs=0.03)
    assert r_pad.longest_silence_s >= 3.9


def test_digital_silence():
    report = dx.analyze(AudioSignal(np.zeros(16_000, np.float32), 16_000))
    assert report.silence.is_digital_silence and report.silence.active_ratio == 0.0


def test_rt60_increases_with_reverb():
    clean, _ = synth.speech_like(8.0, 16_000, seed=5)
    dry = dx.analyze(clean).reverb
    wet = dx.analyze(synth.add_reverb(clean, 0.8)).reverb
    assert wet.rt60_s is not None
    assert 0.4 <= wet.rt60_s <= 1.6
    assert (dry.rt60_s or 0.0) < wet.rt60_s


def test_bandwidth_flags_narrowband(speech8k):
    upsampled = speech8k[0].resample(16_000)
    wide = synth.add_noise(synth.speech_like(2.0, 16_000)[0], 30)
    assert dx.analyze(upsampled).effective_bandwidth_hz < 4_200
    assert dx.analyze(wide).effective_bandwidth_hz > 7_000


def test_compare_delta(speech16k):
    clean, mask = speech16k
    pre = dx.analyze(synth.add_noise(clean, 5, mask))
    post = dx.analyze(synth.add_noise(clean, 20, mask))
    delta = dx.compare(pre, post)
    assert delta.snr_db is not None and delta.snr_db > 10
    assert delta.noise_floor_db is not None and delta.noise_floor_db < 0


@pytest.mark.models
def test_dnsmos_ranks_clean_above_noisy(speech16k, dnsmos_path):
    scorer = DNSMOSScorer(dnsmos_path)
    clean, mask = speech16k
    s_clean = scorer.score(clean)
    s_noisy = scorer.score(synth.add_noise(clean, 0, mask))
    for s in (s_clean, s_noisy):
        assert 1.0 <= s.ovrl <= 5.0 and s.windows >= 1
    assert s_clean.bak > s_noisy.bak
