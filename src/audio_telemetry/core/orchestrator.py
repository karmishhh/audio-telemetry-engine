"""Builds the processing DAG from a :class:`PipelineConfig` and assembles the report.

    decode ─► diagnostics_pre ─► enhance_<backend> ─► vad ─► diarization ─► profiling
                                                                       └─► diagnostics_post

* VAD and profiling run on the *enhanced* signal (cleaner boundaries & pitch);
  diarization runs on the raw signal (``diarization.pick_source``: enhancement blurs
  voices). Diarization turns are not trimmed to VAD speech.
* ``diagnostics_post`` (and the before/after delta) only runs when an enhancer is active.
* Disabled stages stay in the chain as ``skipped`` so the UI latency bar is stable.
"""

from __future__ import annotations

from dataclasses import dataclass

from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.core.pipeline import Pipeline, PipelineContext
from audio_telemetry.processors.codec import DecodeStage
from audio_telemetry.processors.diagnostics import DiagnosticsStage
from audio_telemetry.processors.diarization import DiarizationStage
from audio_telemetry.processors.dnsmos import get_default_scorer
from audio_telemetry.processors.enhancer import EnhanceStage
from audio_telemetry.processors.profiling import ProfilingStage
from audio_telemetry.processors.vad import VADParams, VADStage
from audio_telemetry.schemas import PipelineConfig, PipelineReport, RawHints


def build_pipeline(cfg: PipelineConfig) -> Pipeline:
    dnsmos = get_default_scorer() if cfg.dnsmos else None
    enhancing = cfg.enhancer != "none"
    stages = [
        DecodeStage(target_sr=cfg.working_sample_rate),
        DiagnosticsStage("pre", dnsmos=dnsmos),
        EnhanceStage(cfg.enhancer, mix=cfg.enhancer_mix),
        VADStage(VADParams(threshold=cfg.vad_threshold), enabled=cfg.vad),
        DiarizationStage(cfg.diarizer, cfg.num_speakers, enabled=cfg.diarization),
        ProfilingStage(enabled=cfg.profiling),
        DiagnosticsStage("post", dnsmos=dnsmos, enabled=enhancing),
    ]
    return Pipeline(stages)


@dataclass
class ProcessResult:
    report: PipelineReport
    context: PipelineContext

    @property
    def output_signal(self) -> AudioSignal:
        """Best signal to export: enhanced at the model's native rate if available."""
        return self.context.get("enhanced_signal") or self.context["signal"]


def process(
    data: bytes,
    cfg: PipelineConfig | None = None,
    filename: str | None = None,
    hints: RawHints | None = None,
) -> ProcessResult:
    cfg = cfg or PipelineConfig()
    ctx = build_pipeline(cfg).run(raw_bytes=data, filename=filename, hints=hints)
    report = PipelineReport(
        config=cfg,
        codec=ctx["codec_info"],
        quality_pre=ctx["quality_pre"],
        quality_post=ctx.get("quality_post"),
        quality_delta=ctx.get("quality_delta"),
        enhancement=ctx.get("enhancement"),
        vad=ctx.get("vad"),
        diarization=ctx.get("diarization"),
        speakers=ctx.get("speakers") or [],
        telemetry=ctx["telemetry"],
    )
    return ProcessResult(report=report, context=ctx)
