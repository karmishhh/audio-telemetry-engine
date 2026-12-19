"""Speaker profiling: F0 (vectorised YIN), voice-pitch gender estimate, speaking rate.

Gender here is a *perceived voice class* — the signal telephony analytics use for
routing/QA — not a claim about identity. By default it comes from median F0 (boundary
165 Hz); voices in the ~155–175 Hz overlap band stay ``"unknown"``. Optionally
(``settings.gender_embedding``) a linear probe on TitaNet speaker embeddings
(:mod:`audio_telemetry.processors.gender`) is fused in log-odds space. It is off because it
fails out of domain: see ``scripts/gender_ami.py``.

Speaking rate counts syllable nuclei (de Jong & Wempe 2009 style): peaks of the
300–2500 Hz band energy that are voiced, prominent (≥ 2 dB dips) and ≥ 100 ms apart.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sps

from audio_telemetry.config import get_settings
from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.core.pipeline import PipelineContext, Stage
from audio_telemetry.processors import gender as gender_model
from audio_telemetry.schemas import DiarizationResult, SpeakerProfile, SpeechSegment

HOP_S = 0.010


@dataclass(frozen=True)
class F0Track:
    f0_hz: np.ndarray  # NaN where unvoiced
    hop_s: float

    @property
    def voiced(self) -> np.ndarray:
        return ~np.isnan(self.f0_hz)


def yin(
    x: np.ndarray,
    sr: int,
    fmin: float = 60.0,
    fmax: float = 400.0,
    frame_s: float = 0.05,
    hop_s: float = HOP_S,
    threshold: float = 0.15,
    max_aperiodicity: float = 0.30,
) -> F0Track:
    """Vectorised YIN (de Cheveigné & Kawahara 2002): every frame in one FFT batch."""
    tau_min, tau_max = int(sr / fmax), int(sr / fmin)
    n = max(int(frame_s * sr), tau_max * 2)
    hop = int(hop_s * sr)
    w = n - tau_max
    if x.size < n:
        return F0Track(np.full(0, np.nan), hop_s)
    frames = np.lib.stride_tricks.sliding_window_view(x.astype(np.float64), n)[::hop]

    # d(τ) = Σ x_j² + Σ x_{j+τ}² − 2 Σ x_j x_{j+τ},   j ∈ [0, W)
    nfft = 1 << int(np.ceil(np.log2(n + w)))
    cross = np.fft.irfft(
        np.fft.rfft(frames, nfft) * np.conj(np.fft.rfft(frames[:, :w], nfft)), nfft
    )[:, : tau_max + 1]
    sq = np.concatenate([np.zeros((frames.shape[0], 1)), np.cumsum(frames**2, axis=1)], axis=1)
    taus = np.arange(tau_max + 1)
    e0 = sq[:, w][:, None]
    e_tau = sq[:, taus + w] - sq[:, taus]
    d = np.maximum(e0 + e_tau - 2 * cross, 0.0)

    # cumulative-mean-normalised difference
    cmnd = np.ones_like(d)
    cums = np.cumsum(d[:, 1:], axis=1)
    cmnd[:, 1:] = d[:, 1:] * taus[1:] / np.maximum(cums, 1e-12)

    region = cmnd[:, tau_min : tau_max + 1]
    below = region < threshold
    has = below.any(axis=1)
    first = np.where(has, below.argmax(axis=1), region.argmin(axis=1))
    # walk to the local minimum following the first threshold crossing
    rising = np.concatenate([region[:, 1:] > region[:, :-1], np.ones((region.shape[0], 1), bool)],
                            axis=1)  # fmt: skip
    rising &= np.arange(region.shape[1])[None, :] >= first[:, None]
    best = rising.argmax(axis=1)
    rows = np.arange(region.shape[0])
    aper = region[rows, best]

    # parabolic interpolation for sub-sample lag
    b = np.clip(best, 1, region.shape[1] - 2)
    y0, y1, y2 = region[rows, b - 1], region[rows, b], region[rows, b + 1]
    denom = y0 - 2 * y1 + y2
    ok = np.abs(denom) > 1e-12
    shift = np.divide(0.5 * (y0 - y2), denom, out=np.zeros_like(denom), where=ok)
    tau = tau_min + b + np.clip(shift, -1, 1)

    energy = sq[:, n] / n
    loud = 10 * np.log10(np.maximum(energy, 1e-12)) > -50.0
    f0 = np.where((aper < max_aperiodicity) & loud, sr / tau, np.nan)
    return F0Track(f0, hop_s)


def syllable_rate(x: np.ndarray, sr: int, f0: F0Track, speech_s: float) -> float | None:
    if speech_s < 0.5 or x.size < sr // 4:
        return None
    hi = min(2_500.0, 0.45 * sr)
    sos = sps.butter(4, [300.0, hi], btype="band", fs=sr, output="sos")
    band = sps.sosfiltfilt(sos, x)
    hop = int(HOP_S * sr)
    win = int(0.03 * sr)
    frames = np.lib.stride_tricks.sliding_window_view(band, win)[::hop]
    env = 10 * np.log10(np.maximum(np.mean(frames**2, axis=1), 1e-12))
    env = np.convolve(env, np.hanning(7) / np.hanning(7).sum(), mode="same")
    peaks, _ = sps.find_peaks(
        env, prominence=2.0, distance=int(0.10 / HOP_S), height=env.max() - 25.0
    )
    voiced = f0.voiced
    if voiced.size:
        # a nucleus must be voiced within ±20 ms
        ok = [voiced[max(0, p - 2) : p + 3].any() for p in peaks if p < voiced.size + 2]
        peaks = peaks[: len(ok)][np.asarray(ok, bool)] if ok else peaks[:0]
    return round(len(peaks) / speech_s, 2)


F0_BOUNDARY_HZ = 165.0
F0_SCALE_HZ = 10.0
W_EMBEDDING, W_F0 = 1.0, 0.5  # log-odds fusion weights


def f0_logit_female(median_f0: float) -> float:
    return float(np.clip((median_f0 - F0_BOUNDARY_HZ) / F0_SCALE_HZ, -6.0, 6.0))


def classify_gender(
    median_f0: float | None, voiced_s: float, emb_logit: float | None = None
) -> tuple[str, float, str]:
    """Fuse the F0 prior with the (optional) embedding probe in log-odds space.

    Returns ``(label, confidence, method)``; ``unknown`` when confidence < 0.5.
    """
    f0_ok = median_f0 is not None and voiced_s >= 0.3
    if not f0_ok and emb_logit is None:
        return "unknown", 0.0, "none"
    logit = 0.0
    if emb_logit is not None:
        logit += W_EMBEDDING * float(np.clip(emb_logit, -12, 12))
    if f0_ok:
        logit += (W_F0 if emb_logit is not None else 1.0) * f0_logit_female(median_f0)
    p_female = 1.0 / (1.0 + np.exp(-logit))
    confidence = round(float(abs(2 * p_female - 1)), 3)
    method = "embedding+f0" if emb_logit is not None else "f0"
    if confidence < 0.5:
        return "unknown", confidence, method
    return ("female" if p_female > 0.5 else "male"), confidence, method


def gender_from_f0(median_f0: float | None, voiced_s: float) -> tuple[str, float]:
    label, conf, _ = classify_gender(median_f0, voiced_s)
    return label, conf


def profile(
    signal: AudioSignal,
    speaker: str = "SPEAKER_00",
    speech_s: float | None = None,
    use_embedding: bool | None = None,
) -> SpeakerProfile:
    """``use_embedding`` defaults to ``settings.gender_embedding`` (off: pitch only)."""
    if use_embedding is None:
        use_embedding = get_settings().gender_embedding
    sig = signal.to_mono()
    x, sr = sig.samples, sig.sample_rate
    track = yin(x, sr)
    voiced_f0 = track.f0_hz[track.voiced]
    voiced_s = voiced_f0.size * track.hop_s
    med = float(np.median(voiced_f0)) if voiced_f0.size >= 10 else None
    iqr = float(np.subtract(*np.percentile(voiced_f0, [75, 25]))) if med else None
    emb_logit = gender_model.embedding_logit_female(sig) if use_embedding else None
    gender, conf, method = classify_gender(med, voiced_s, emb_logit)
    spk_s = sig.duration_s if speech_s is None else speech_s
    return SpeakerProfile(
        speaker=speaker,
        speech_s=round(spk_s, 3),
        f0_median_hz=None if med is None else round(med, 1),
        f0_iqr_hz=None if iqr is None else round(iqr, 1),
        voiced_ratio=round(float(track.voiced.mean()) if track.voiced.size else 0.0, 3),
        gender=gender,  # type: ignore[arg-type]
        gender_confidence=conf,
        gender_method=method,  # type: ignore[arg-type]
        speaking_rate_sps=syllable_rate(x, sr, track, spk_s),
    )


def _concat(signal: AudioSignal, spans: list[tuple[float, float]]) -> AudioSignal:
    sr = signal.sample_rate
    parts = [signal.samples[int(s * sr) : int(e * sr)] for s, e in spans if e > s]
    return AudioSignal(np.concatenate(parts) if parts else np.zeros(0, np.float32), sr)


def profile_speakers(
    signal: AudioSignal,
    vad_segments: list[SpeechSegment] | None = None,
    diarization: DiarizationResult | None = None,
) -> list[SpeakerProfile]:
    mono = signal.to_mono()
    if diarization and diarization.turns:
        out = []
        for spk in sorted({t.speaker for t in diarization.turns}):
            spans = [(t.start_s, t.end_s) for t in diarization.turns if t.speaker == spk]
            seg = _concat(mono, spans)
            if seg.duration_s >= 0.3:
                out.append(profile(seg, spk, sum(e - s for s, e in spans)))
        return out
    if vad_segments:
        spans = [(s.start_s, s.end_s) for s in vad_segments]
        return [profile(_concat(mono, spans), "SPEAKER_00", sum(e - s for s, e in spans))]
    return [profile(mono)]


class ProfilingStage(Stage):
    name = "profiling"
    requires = ("signal",)
    provides = ("speakers",)

    def prepare(self) -> None:
        if get_settings().gender_embedding and gender_model.available()[0]:
            gender_model.get_embedder()
            gender_model.get_head()

    def process(self, ctx: PipelineContext) -> None:
        vad = ctx.get("vad")
        ctx["speakers"] = profile_speakers(
            ctx["signal"], vad.segments if vad else None, ctx.get("diarization")
        )
