"""Pydantic schemas shared by processors, pipeline and API."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, computed_field

# --------------------------------------------------------------------------------------
# Codec / container metadata
# --------------------------------------------------------------------------------------


class Container(str, Enum):
    WAV = "wav"
    FLAC = "flac"
    OGG = "ogg"
    WEBM = "webm"
    MP3 = "mp3"
    MP4 = "mp4"
    AIFF = "aiff"
    AU = "au"
    RAW = "raw"  # headerless stream
    UNKNOWN = "unknown"


class Codec(str, Enum):
    PCM_U8 = "pcm_u8"
    PCM_S16LE = "pcm_s16le"
    PCM_S24LE = "pcm_s24le"
    PCM_S32LE = "pcm_s32le"
    PCM_F32LE = "pcm_f32le"
    PCM_F64LE = "pcm_f64le"
    PCM_S16BE = "pcm_s16be"
    PCM_MULAW = "pcm_mulaw"
    PCM_ALAW = "pcm_alaw"
    FLAC = "flac"
    MP3 = "mp3"
    OPUS = "opus"
    VORBIS = "vorbis"
    AAC = "aac"
    UNKNOWN = "unknown"


_CODEC_LABEL = {
    Codec.PCM_MULAW: "G.711 μ-law",
    Codec.PCM_ALAW: "G.711 A-law",
    Codec.PCM_S16LE: "PCM S16LE",
    Codec.PCM_S16BE: "PCM S16BE",
    Codec.PCM_S24LE: "PCM S24LE",
    Codec.PCM_S32LE: "PCM S32LE",
    Codec.PCM_F32LE: "PCM F32LE",
    Codec.PCM_F64LE: "PCM F64LE",
    Codec.PCM_U8: "PCM U8",
}


class CodecInfo(BaseModel):
    """Everything we could learn about an input before decoding it."""

    container: Container
    codec: Codec
    sample_rate: int
    channels: int
    bit_depth: int | None = Field(None, description="Bits/sample for PCM-like codecs.")
    bitrate_kbps: float | None = None
    duration_s: float | None = None
    detection_method: Literal["header", "probe", "heuristic", "hint"]
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    is_headerless: bool = False
    sample_rate_assumed: bool = Field(
        False, description="True when the rate could not be read from the stream itself."
    )
    notes: list[str] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def badge(self) -> str:
        """UI badge, e.g. ``G.711 μ-law | 8000Hz | Mono | 64kbps``."""
        label = _CODEC_LABEL.get(self.codec, self.codec.value.upper())
        ch = {1: "Mono", 2: "Stereo"}.get(self.channels, f"{self.channels}ch")
        parts = [label, f"{self.sample_rate}Hz", ch]
        if self.bitrate_kbps:
            parts.append(f"{self.bitrate_kbps:.0f}kbps")
        return " | ".join(parts)


class RawHints(BaseModel):
    """Caller-provided hints for headerless streams (e.g. SIP/RTP payload dumps)."""

    codec: Literal["pcm_s16le", "pcm_s16be", "pcm_mulaw", "pcm_alaw"] | None = None
    sample_rate: int | None = Field(None, gt=0)
    channels: int = Field(1, ge=1, le=8)


# --------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------


class ExportFormat(str, Enum):
    WAV = "wav"
    FLAC = "flac"
    MP3 = "mp3"
    OPUS = "opus"  # Ogg/Opus
    MULAW = "mulaw"
    ALAW = "alaw"
    PCM_S16LE = "pcm_s16le"  # headerless


class ExportSpec(BaseModel):
    format: ExportFormat
    sample_rate: int = Field(16_000, gt=0)
    bit_depth: Literal[16, 24, 32] = 16  # WAV/FLAC only (32 = float WAV)
    headerless: bool = Field(
        False, description="For G.711: emit raw payload bytes instead of a WAV wrapper."
    )
    bitrate_kbps: int | None = Field(None, description="MP3/Opus target bitrate.")


EXPORT_PRESETS: dict[str, ExportSpec] = {
    "wav_16k_pcm16": ExportSpec(format=ExportFormat.WAV, sample_rate=16_000),
    "wav_8k_pcm16": ExportSpec(format=ExportFormat.WAV, sample_rate=8_000),
    "wav_48k_pcm24": ExportSpec(format=ExportFormat.WAV, sample_rate=48_000, bit_depth=24),
    "flac_16k": ExportSpec(format=ExportFormat.FLAC, sample_rate=16_000),
    "ulaw_8k": ExportSpec(format=ExportFormat.MULAW, sample_rate=8_000, headerless=True),
    "alaw_8k": ExportSpec(format=ExportFormat.ALAW, sample_rate=8_000, headerless=True),
    "wav_ulaw_8k": ExportSpec(format=ExportFormat.MULAW, sample_rate=8_000),
    "wav_alaw_8k": ExportSpec(format=ExportFormat.ALAW, sample_rate=8_000),
    "raw_16k_s16le": ExportSpec(format=ExportFormat.PCM_S16LE, sample_rate=16_000),
    "mp3_16k": ExportSpec(format=ExportFormat.MP3, sample_rate=16_000, bitrate_kbps=64),
    "opus_16k": ExportSpec(format=ExportFormat.OPUS, sample_rate=16_000, bitrate_kbps=24),
    "opus_48k": ExportSpec(format=ExportFormat.OPUS, sample_rate=48_000, bitrate_kbps=48),
}


# --------------------------------------------------------------------------------------
# Quality diagnostics
# --------------------------------------------------------------------------------------


class ClippingReport(BaseModel):
    peak_abs: float
    clipped_samples: int
    clip_ratio: float
    clipped_runs: int
    longest_run: int
    is_clipped: bool


class SilenceReport(BaseModel):
    threshold_dbfs: float
    silence_ratio: float = Field(description="Fraction of frames classified as dead air.")
    active_ratio: float = Field(description="Energy-based activity; VAD refines this in Phase 2.")
    longest_silence_s: float
    is_digital_silence: bool


class ReverbReport(BaseModel):
    rt60_s: float | None = Field(None, description="Blind decay-rate RT60 estimate.")
    decay_segments: int = 0
    confidence: Literal["none", "low", "medium", "high"] = "none"


class DNSMOSScores(BaseModel):
    sig: float = Field(description="Speech signal quality (1-5)")
    bak: float = Field(description="Background noise intrusiveness (1-5, higher=cleaner)")
    ovrl: float = Field(description="Overall quality (1-5)")
    windows: int


class QualityReport(BaseModel):
    duration_s: float
    sample_rate: int
    peak_dbfs: float
    rms_dbfs: float
    crest_factor_db: float
    dc_offset: float
    noise_floor_dbfs: float
    snr_db: float | None = Field(description="Blind (non-intrusive) SNR estimate.")
    effective_bandwidth_hz: float
    noise_variability_db: float | None = Field(
        None, description="Std of the minimum-statistics noise-floor track: ~0 = stationary."
    )
    noise_flatness: float | None = Field(
        None, description="Spectral flatness of the quietest frames: 1 = white, →0 = tonal."
    )
    clipping: ClippingReport
    silence: SilenceReport
    reverb: ReverbReport
    dnsmos: DNSMOSScores | None = None


class QualityDelta(BaseModel):
    snr_db: float | None = None
    dnsmos_ovrl: float | None = None
    dnsmos_sig: float | None = None
    dnsmos_bak: float | None = None
    noise_floor_db: float | None = None
    active_ratio: float | None = None


# --------------------------------------------------------------------------------------
# Pipeline telemetry
# --------------------------------------------------------------------------------------


class StageTiming(BaseModel):
    stage: str
    ms: float = Field(description="Processing time for this request (models already loaded).")
    setup_ms: float = Field(0.0, description="One-off model loading paid by this request.")
    skipped: bool = False


class PipelineTelemetry(BaseModel):
    stages: list[StageTiming]
    total_ms: float = Field(description="Processing time, excluding setup_ms.")
    setup_ms: float = Field(0.0, description="Cold-start model loading (0 once warm).")
    audio_duration_s: float

    @computed_field  # type: ignore[prop-decorator]
    @property
    def rtf(self) -> float | None:
        """Real-time factor: processing time / audio duration (lower is faster).

        Excludes ``setup_ms`` so a cold CLI run and a warm server report the same RTF.
        """
        if self.audio_duration_s <= 0:
            return None
        return round(self.total_ms / 1000.0 / self.audio_duration_s, 4)


# --------------------------------------------------------------------------------------
# Phase 2: VAD, enhancement, diarization, speaker profiling
# --------------------------------------------------------------------------------------


class SpeechSegment(BaseModel):
    start_s: float
    end_s: float

    @computed_field  # type: ignore[prop-decorator]
    @property
    def duration_s(self) -> float:
        return round(self.end_s - self.start_s, 3)


class VADResult(BaseModel):
    backend: str = "silero-v5"
    threshold: float
    segments: list[SpeechSegment]
    speech_s: float
    speech_ratio: float
    frame_hop_s: float
    probabilities: list[float] = Field(
        default_factory=list, description="Per-frame speech probability (for UI curves)."
    )


EnhancerName = Literal["none", "gtcrn", "rnnoise", "deepfilternet3", "auto"]


class EnhancementInfo(BaseModel):
    backend: EnhancerName
    sample_rate: int = Field(description="Rate the model ran at (its native rate).")
    algorithmic_latency_ms: float = Field(description="Look-ahead + frame buffering delay.")
    processing_ms: float
    rtf: float
    notes: list[str] = Field(default_factory=list)
    mix: float = Field(1.0, description="Wet fraction: output = mix·enhanced + (1−mix)·raw.")
    routing: dict | None = Field(
        None, description='Router decision when enhancer="auto" (chosen, reason, predictions).'
    )


Gender = Literal["male", "female", "unknown"]


class SpeakerProfile(BaseModel):
    speaker: str
    speech_s: float
    f0_median_hz: float | None
    f0_iqr_hz: float | None
    voiced_ratio: float
    gender: Gender
    gender_confidence: float = Field(ge=0.0, le=1.0)
    gender_method: Literal["f0", "embedding+f0", "none"] = "f0"
    speaking_rate_sps: float | None = Field(None, description="Syllable nuclei per second.")


class SpeakerTurn(BaseModel):
    start_s: float
    end_s: float
    speaker: str


class DiarizationResult(BaseModel):
    backend: str
    num_speakers: int
    turns: list[SpeakerTurn]
    notes: list[str] = Field(default_factory=list)


DiarizerName = Literal["auto", "sherpa-onnx", "nemo-sortformer", "single"]


class PipelineConfig(BaseModel):
    """What the UI / API caller toggles per request."""

    enhancer: EnhancerName = "gtcrn"
    enhancer_mix: float = Field(
        1.0, gt=0.0, le=1.0,
        description="Dry/wet: output = mix·enhanced + (1−mix)·raw. ~0.25 is ASR-friendly "
        "(benchmarks/blend_base.en.md); 1.0 = fully enhanced, best for listening.",
    )  # fmt: skip
    vad: bool = True
    vad_threshold: float = Field(0.5, ge=0.05, le=0.95)
    diarization: bool = False
    diarizer: DiarizerName = "auto"
    num_speakers: int | None = Field(None, ge=1, le=8, description="Known speaker count.")
    profiling: bool = True
    dnsmos: bool = True
    working_sample_rate: Literal[8_000, 16_000] = 16_000


class PipelineReport(BaseModel):
    """The full JSON telemetry report served to the UI / downloadable."""

    config: PipelineConfig
    codec: CodecInfo
    quality_pre: QualityReport
    quality_post: QualityReport | None = None
    quality_delta: QualityDelta | None = None
    enhancement: EnhancementInfo | None = None
    vad: VADResult | None = None
    diarization: DiarizationResult | None = None
    speakers: list[SpeakerProfile] = Field(default_factory=list)
    telemetry: PipelineTelemetry


# --------------------------------------------------------------------------------------
# Phase 3: live streaming
# --------------------------------------------------------------------------------------

StreamEncoding = Literal["pcm_s16le", "pcm_f32le", "pcm_mulaw", "pcm_alaw"]


class StreamConfig(BaseModel):
    """First message of a ``/v1/stream`` WebSocket session (``{"type": "start", ...}``)."""

    sample_rate: int = Field(48_000, ge=8_000, le=96_000)
    encoding: StreamEncoding = "pcm_s16le"
    enhancer: EnhancerName = "rnnoise"
    enhancer_mix: float = Field(1.0, gt=0.0, le=1.0, description="Dry/wet (see PipelineConfig).")
    vad: bool = True
    vad_threshold: float = Field(0.5, ge=0.05, le=0.95)
    return_audio: bool = Field(True, description="Send enhanced audio back (same encoding/rate).")
    telemetry_interval_ms: int = Field(250, ge=50, le=5_000)
    mel: bool = True
    n_mels: int = Field(64, ge=16, le=128)
    record: bool = Field(True, description="Keep audio for the end-of-session report + job.")
    # End-of-session analysis on the recording (needs record=True). Diarization and
    # profiling need the whole recording, so they run once, after "stop", off the hot path.
    dnsmos: bool = Field(True, description="Score pre/post DNSMOS in the session report.")
    diarization: bool = False
    num_speakers: int | None = Field(None, ge=1, le=8)
    profiling: bool = False
