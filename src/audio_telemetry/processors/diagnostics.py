"""Signal-level degradation diagnostics (run pre- *and* post-enhancement).

All estimators are blind / reference-free, because production pre-ASR traffic never comes
with a clean reference. Intrusive metrics (:func:`snr_intrusive`, :func:`si_sdr`) are
provided for offline benchmarking against synthetic clean+noise mixtures.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.core.pipeline import PipelineContext, Stage
from audio_telemetry.processors.dnsmos import DNSMOSScorer
from audio_telemetry.schemas import (
    ClippingReport,
    QualityDelta,
    QualityReport,
    ReverbReport,
    SilenceReport,
)

EPS = 1e-12
FRAME_S = 0.025
HOP_S = 0.010


def _db(power: np.ndarray | float) -> np.ndarray | float:
    return 10.0 * np.log10(np.maximum(power, EPS))


def _smooth(x: np.ndarray, width: int = 5) -> np.ndarray:
    """Moving average with edge padding (zero-padding would fake rises/falls at the ends)."""
    if x.size == 0:
        return x
    half = width // 2
    padded = np.pad(x, (half, width - 1 - half), mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")


def frame_power(x: np.ndarray, sr: int, frame_s: float = FRAME_S, hop_s: float = HOP_S):
    """Mean-square power per frame, shape ``(n_frames,)``."""
    win, hop = max(int(frame_s * sr), 1), max(int(hop_s * sr), 1)
    if x.size < win:
        x = np.pad(x, (0, win - x.size))
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    return np.mean(frames.astype(np.float64) ** 2, axis=1)


# ------------------------------------------------------------------------------ SNR


def estimate_noise_and_snr(power: np.ndarray, activity_margin_db: float = 3.0, iterations: int = 3):
    """Blind SNR from the frame-power distribution.

    Seed the noise floor with the quietest 10 % of frames, then iteratively re-estimate it
    as the mean of all frames within ``activity_margin_db`` of the floor. The seed alone is
    biased low for coloured/non-stationary noise (pink-noise frame power fluctuates a lot),
    which inflated SNR by 2-3 dB. Frames above the floor + margin are "active" (speech+noise)
    and SNR = (P_active - P_noise) / P_noise.
    """
    level = _db(power)
    sorted_p = np.sort(power)
    seed = float(np.mean(sorted_p[: max(1, int(0.10 * sorted_p.size))]))
    p_noise = seed
    for _ in range(iterations):
        inactive = power[level <= _db(p_noise) + activity_margin_db]
        if inactive.size:
            p_noise = float(np.mean(inactive))
    active = power[level > _db(p_noise) + activity_margin_db]
    if active.size == 0:  # very low SNR: the refined floor swallows speech; use the seed
        p_noise = seed
        active = power[level > _db(p_noise) + activity_margin_db]
    noise_db = float(_db(p_noise))
    if active.size == 0:
        return noise_db, None
    if p_noise < 1e-10:  # digital silence floor -> effectively noiseless
        return noise_db, 80.0
    snr = float(_db(max(float(np.mean(active)) - p_noise, EPS) / p_noise))
    return noise_db, float(np.clip(snr, -20.0, 80.0))


def snr_intrusive(reference: np.ndarray, test: np.ndarray) -> float:
    n = min(reference.size, test.size)
    ref, noise = reference[:n], test[:n] - reference[:n]
    return float(_db(np.sum(ref**2) / max(np.sum(noise**2), EPS)))


def si_sdr(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Scale-invariant SDR (dB)."""
    n = min(reference.size, estimate.size)
    ref = reference[:n].astype(np.float64) - reference[:n].mean()
    est = estimate[:n].astype(np.float64) - estimate[:n].mean()
    target = np.dot(est, ref) / max(np.dot(ref, ref), EPS) * ref
    return float(_db(np.sum(target**2) / max(np.sum((est - target) ** 2), EPS)))


# ------------------------------------------------------------------------- Clipping


def detect_clipping(x: np.ndarray, min_run: int = 3) -> ClippingReport:
    """Flat-top detection: runs of ≥ ``min_run`` consecutive samples pinned at the peak.

    Works for hard digital clipping at 0 dBFS *and* clipping that was later attenuated
    (peak < 1.0), which a fixed 0.99 threshold would miss.
    """
    a = np.abs(x)
    peak = float(a.max()) if a.size else 0.0
    if peak < 1e-4:
        return ClippingReport(
            peak_abs=peak, clipped_samples=0, clip_ratio=0.0, clipped_runs=0, longest_run=0,
            is_clipped=False,
        )  # fmt: skip
    tol = max(peak * 1e-5, 0.5 / 32768)
    pinned = a >= peak - tol
    # run-length encode the boolean mask
    edges = np.diff(np.concatenate(([0], pinned.view(np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    lengths = ends - starts
    runs = lengths[lengths >= min_run]
    clipped = int(runs.sum())
    ratio = clipped / a.size
    return ClippingReport(
        peak_abs=round(peak, 6),
        clipped_samples=clipped,
        clip_ratio=round(ratio, 6),
        clipped_runs=int(runs.size),
        longest_run=int(lengths.max()) if lengths.size else 0,
        is_clipped=bool(runs.size >= 2 and ratio >= 1e-4),
    )


# -------------------------------------------------------------------------- Silence


def analyze_silence(
    power: np.ndarray, noise_db: float, hop_s: float = HOP_S, abs_floor_dbfs: float = -55.0
) -> SilenceReport:
    level = _db(power)
    threshold = max(noise_db + 6.0, abs_floor_dbfs)
    active = level > threshold
    silent = ~active
    edges = np.diff(np.concatenate(([0], silent.view(np.int8), [0])))
    run_lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return SilenceReport(
        threshold_dbfs=round(float(threshold), 2),
        silence_ratio=round(float(silent.mean()), 4),
        active_ratio=round(float(active.mean()), 4),
        longest_silence_s=round(float(run_lengths.max() * hop_s) if run_lengths.size else 0.0, 3),
        is_digital_silence=bool(np.max(power) < 1e-10),
    )


# ------------------------------------------------------------------------ Reverb


def estimate_rt60(
    power: np.ndarray,
    noise_db: float,
    hop_s: float = HOP_S,
    min_frames: int = 6,
    min_drop_db: float = 10.0,
) -> ReverbReport:
    """Blind RT60 from free-decay regions of the smoothed energy envelope.

    After each sound offset the envelope decays at a rate set by the room. We find strictly
    falling runs (≥ ``min_frames`` long, ≥ ``min_drop_db`` deep, above noise + 5 dB),
    regress dB-vs-time for each, extrapolate to −60 dB and take the median. Fast drops from
    dry speech offsets are too short to qualify, so a dry signal yields few/no segments.
    """
    level = _smooth(_db(power))
    floor = noise_db + 5.0
    falling = np.diff(level) < 0
    edges = np.diff(np.concatenate(([0], falling.view(np.int8), [0])))
    estimates: list[float] = []
    for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
        seg = level[s : e + 1]
        seg = seg[seg > floor]
        if seg.size < min_frames or seg[0] - seg[-1] < min_drop_db:
            continue
        t = np.arange(seg.size) * hop_s
        slope = np.polyfit(t, seg, 1)[0]  # dB/s
        if slope < -1.0:
            estimates.append(-60.0 / slope)
    n = len(estimates)
    if n < 2:
        return ReverbReport(rt60_s=None, decay_segments=n, confidence="none")
    confidence = "high" if n >= 10 else "medium" if n >= 5 else "low"
    return ReverbReport(
        rt60_s=round(float(np.median(estimates)), 3), decay_segments=n, confidence=confidence
    )


# ---------------------------------------------------------------------- Bandwidth


def effective_bandwidth(x: np.ndarray, sr: int, dynamic_range_db: float = 60.0) -> float:
    """Highest frequency whose smoothed PSD is within ``dynamic_range_db`` of the peak.

    Flags narrowband audio that was upsampled (e.g. 8 kHz G.711 → 16 kHz: ~3.4–4 kHz).
    """
    if x.size < 64:
        return sr / 2
    nper = min(1024, 1 << int(np.log2(x.size)))
    freqs, psd = sps.welch(x, fs=sr, nperseg=nper)
    psd_db = _smooth(_db(psd))
    above = np.flatnonzero(psd_db > psd_db.max() - dynamic_range_db)
    return float(freqs[above[-1]]) if above.size else 0.0


# ------------------------------------------------------------------ Noise character


def noise_character(
    x: np.ndarray, sr: int, power: np.ndarray, hop_s: float = HOP_S
) -> tuple[float | None, float | None]:
    """``(variability_db, flatness)`` of the background noise.

    * variability: track the noise floor with minimum statistics (rolling 0.5 s minimum of
      frame level), then take its standard deviation — air-con/hum ≈ 1 dB, babble/typing
      several dB. This is what decides whether a stationary-noise suppressor (RNNoise) or
      a non-stationary one (DeepFilterNet) is appropriate.
    * flatness: Wiener entropy of the quietest 20 % of frames' spectra.
    """
    if power.size < 60:
        return None, None
    level = _db(power)
    win = max(int(0.5 / hop_s), 1)
    track = np.lib.stride_tricks.sliding_window_view(
        np.pad(level, (win // 2, win - 1 - win // 2), mode="edge"), win
    ).min(axis=1)
    variability = float(np.std(track))

    n_fft = 512
    if x.size < n_fft * 4:
        return round(variability, 2), None
    frames = np.lib.stride_tricks.sliding_window_view(x.astype(np.float64), n_fft)[:: n_fft // 2]
    spec = np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=1)) ** 2 + 1e-12
    quiet = spec[np.argsort(spec.sum(axis=1))[: max(1, frames.shape[0] // 5)]]
    hi = int(min(sr / 2, 7_500) / (sr / n_fft))  # ignore the empty band of upsampled audio
    band = quiet[:, 2:hi]
    flatness = np.exp(np.mean(np.log(band), axis=1)) / np.mean(band, axis=1)
    return round(variability, 2), round(float(np.median(flatness)), 4)


# --------------------------------------------------------------------------- API


def analyze(signal: AudioSignal, dnsmos: DNSMOSScorer | None = None) -> QualityReport:
    mono = signal.to_mono()
    x, sr = mono.samples, mono.sample_rate
    power = frame_power(x, sr)
    noise_db, snr = estimate_noise_and_snr(power)

    peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if x.size else 0.0
    peak_db = 20 * np.log10(max(peak, 1e-9))
    rms_db = 20 * np.log10(max(rms, 1e-9))
    silence = analyze_silence(power, noise_db)
    variability, flatness = noise_character(x, sr, power)

    return QualityReport(
        duration_s=round(mono.duration_s, 4),
        sample_rate=sr,
        peak_dbfs=round(float(peak_db), 2),
        rms_dbfs=round(float(rms_db), 2),
        crest_factor_db=round(float(peak_db - rms_db), 2),
        dc_offset=round(float(np.mean(x)) if x.size else 0.0, 6),
        noise_floor_dbfs=round(noise_db, 2),
        snr_db=None if snr is None else round(snr, 2),
        effective_bandwidth_hz=round(effective_bandwidth(x, sr), 1),
        noise_variability_db=variability,
        noise_flatness=flatness,
        clipping=detect_clipping(x),
        silence=silence,
        reverb=estimate_rt60(power, noise_db),
        dnsmos=dnsmos.score(mono) if (dnsmos and not silence.is_digital_silence) else None,
    )


def compare(pre: QualityReport, post: QualityReport) -> QualityDelta:
    def d(a: float | None, b: float | None) -> float | None:
        return None if a is None or b is None else round(b - a, 3)

    return QualityDelta(
        snr_db=d(pre.snr_db, post.snr_db),
        dnsmos_ovrl=d(pre.dnsmos and pre.dnsmos.ovrl, post.dnsmos and post.dnsmos.ovrl),
        dnsmos_sig=d(pre.dnsmos and pre.dnsmos.sig, post.dnsmos and post.dnsmos.sig),
        dnsmos_bak=d(pre.dnsmos and pre.dnsmos.bak, post.dnsmos and post.dnsmos.bak),
        noise_floor_db=d(pre.noise_floor_dbfs, post.noise_floor_dbfs),
        active_ratio=d(pre.silence.active_ratio, post.silence.active_ratio),
    )


class DiagnosticsStage(Stage):
    """Computes ``quality_<tag>``; a ``post`` instance also emits ``quality_delta``."""

    requires = ("signal",)

    def __init__(
        self, tag: str = "pre", *, dnsmos: DNSMOSScorer | None = None, enabled: bool = True
    ) -> None:
        super().__init__(enabled=enabled)
        self.tag = tag
        self.name = f"diagnostics_{tag}"
        self.provides = (f"quality_{tag}",) + (("quality_delta",) if tag == "post" else ())
        self.dnsmos = dnsmos

    def prepare(self) -> None:
        if self.dnsmos:
            self.dnsmos.warmup()

    def process(self, ctx: PipelineContext) -> None:
        report = analyze(ctx["signal"], self.dnsmos)
        ctx[f"quality_{self.tag}"] = report
        if self.tag == "post" and "quality_pre" in ctx:
            ctx["quality_delta"] = compare(ctx["quality_pre"], report)
