"""REST endpoints: batch processing, job artefacts, visual features, probe, transcode."""

from __future__ import annotations

import asyncio
from pathlib import PurePath
from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from pydantic import ValidationError

from audio_telemetry.api import workers
from audio_telemetry.api.jobs import Job, JobStore
from audio_telemetry.config import get_settings
from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.processors.codec import CodecError, ExportResult, detect, export, ingest
from audio_telemetry.processors.enhancer import EnhancerUnavailable
from audio_telemetry.processors.spectral import (
    HOP,
    downsample_frames,
    encode_mel,
    log_mel,
    waveform_peaks,
)
from audio_telemetry.processors.vad import speech_mask
from audio_telemetry.schemas import (
    EXPORT_PRESETS,
    CodecInfo,
    PipelineConfig,
    RawHints,
    SpeechSegment,
)

router = APIRouter(prefix="/v1", tags=["batch"])
Variant = Literal["original", "enhanced", "speech"]


def _store(request: Request) -> JobStore:
    return request.app.state.jobs


def _sem(request: Request) -> asyncio.Semaphore:
    return request.app.state.cpu_slots


async def _read_upload(file: UploadFile) -> bytes:
    limit = get_settings().max_upload_mb * 1024 * 1024
    chunks, size = [], 0
    while chunk := await file.read(1 << 20):
        size += len(chunk)
        if size > limit:
            raise HTTPException(413, f"upload exceeds {get_settings().max_upload_mb} MB")
        chunks.append(chunk)
    if size == 0:
        raise HTTPException(422, "empty upload")
    return b"".join(chunks)


def _hints(codec: str | None, sample_rate: int | None) -> RawHints | None:
    if not (codec or sample_rate):
        return None
    try:
        return RawHints(codec=codec, sample_rate=sample_rate)  # type: ignore[arg-type]
    except ValidationError as e:
        raise HTTPException(422, e.errors(include_url=False)) from e


def _links(job_id: str) -> dict[str, str]:
    base = f"/v1/jobs/{job_id}"
    return {
        "report": base,
        "visuals": f"{base}/visuals",
        "original": f"{base}/audio/original",
        "enhanced": f"{base}/audio/enhanced",
        "speech": f"{base}/audio/speech",
    }


@router.post("/process")
async def process_file(
    request: Request,
    file: Annotated[UploadFile, File(description="Audio in any supported format")],
    config: Annotated[str, Form(description="PipelineConfig as JSON")] = "{}",
    codec: Annotated[str | None, Form(description="Headerless codec hint")] = None,
    sample_rate: Annotated[int | None, Form(description="Headerless sample-rate hint")] = None,
) -> dict:
    """Run the full pipeline (in a worker process); returns the report and artefact links."""
    try:
        cfg = PipelineConfig.model_validate_json(config or "{}")
    except ValidationError as e:
        raise HTTPException(422, e.errors(include_url=False)) from e
    data = await _read_upload(file)
    hints = _hints(codec, sample_rate)
    loop = asyncio.get_running_loop()
    try:
        report, packed = await loop.run_in_executor(
            request.app.state.batch_pool, workers.run_job, data, cfg.model_dump_json(),
            file.filename, hints.model_dump_json() if hints else None,
        )  # fmt: skip
    except CodecError as e:
        raise HTTPException(415, str(e)) from e
    except EnhancerUnavailable as e:
        raise HTTPException(400, str(e)) from e
    signals = workers.unpack(packed)
    job = _store(request).put(
        Job("batch", report, signals, PurePath(file.filename or "audio").stem)
    )
    return {"job_id": job.id, "report": report, "links": _links(job.id)}


def _job(request: Request, job_id: str) -> Job:
    job = _store(request).get(job_id)
    if job is None:
        raise HTTPException(404, f"job {job_id} not found or expired")
    return job


@router.get("/jobs/{job_id}")
async def get_report(request: Request, job_id: str) -> dict:
    job = _job(request, job_id)
    return {"job_id": job.id, "kind": job.kind, "report": job.report, "links": _links(job.id)}


@router.delete("/jobs/{job_id}", status_code=204)
async def delete_job(request: Request, job_id: str) -> Response:
    if not _store(request).delete(job_id):
        raise HTTPException(404, f"job {job_id} not found")
    return Response(status_code=204)


def _variant_signal(job: Job, variant: Variant) -> AudioSignal:
    base = job.signals.get("enhanced") or job.signals["original"]
    if variant == "original":
        return job.signals["original"]
    if variant == "enhanced":
        if "enhanced" not in job.signals:
            raise HTTPException(404, "job ran without an enhancer")
        return job.signals["enhanced"]
    vad = job.report.get("vad") or {}
    segs = [SpeechSegment(**s) for s in vad.get("segments", [])]
    if not segs:
        raise HTTPException(404, "no VAD segments for this job")
    mono = base.to_mono()
    return AudioSignal(
        mono.samples[speech_mask(segs, mono.num_frames, mono.sample_rate)], mono.sample_rate
    )


@router.get("/jobs/{job_id}/audio/{variant}")
async def download_audio(
    request: Request,
    job_id: str,
    variant: Variant,
    preset: Annotated[str, Query(description="Export preset name")] = "wav_16k_pcm16",
) -> Response:
    """Transcode a job's audio to any export preset (WAV, FLAC, G.711, Opus, MP3, raw)."""
    if preset not in EXPORT_PRESETS:
        raise HTTPException(422, f"unknown preset; choose from {sorted(EXPORT_PRESETS)}")
    job = _job(request, job_id)
    sig = _variant_signal(job, variant)
    out = await run_in_threadpool(export, sig, EXPORT_PRESETS[preset])
    name = f"{job.filename}.{variant}.{out.extension}"
    return Response(
        out.data,
        media_type=out.mime_type,
        headers={"Content-Disposition": f'attachment; filename="{name}"',
                 "X-Sample-Rate": str(out.sample_rate)},
    )  # fmt: skip


def _visuals(job: Job, width: int, n_mels: int, max_frames: int) -> dict:
    out: dict = {"waveform": {}, "mel": {}}
    for key in ("original", "enhanced"):
        sig = job.signals.get(key)
        if sig is None:
            continue
        mono16 = sig.standardize(16_000)
        db = log_mel(mono16, n_mels=n_mels)
        pooled = downsample_frames(db, max_frames)
        hop_s = HOP / 16_000 * (db.shape[0] / max(pooled.shape[0], 1))
        out["waveform"][key] = waveform_peaks(mono16, width)
        out["mel"][key] = encode_mel(pooled, round(hop_s, 6))
        out["duration_s"] = round(mono16.duration_s, 4)
    r = job.report
    out["vad"] = (r.get("vad") or {}).get("segments", [])
    out["diarization"] = (r.get("diarization") or {}).get("turns", [])
    out["speakers"] = r.get("speakers", [])
    return out


@router.get("/jobs/{job_id}/visuals")
async def get_visuals(
    request: Request,
    job_id: str,
    width: Annotated[int, Query(ge=50, le=8_000)] = 1_200,
    n_mels: Annotated[int, Query(ge=16, le=128)] = 64,
    max_frames: Annotated[int, Query(ge=50, le=8_000)] = 1_200,
) -> dict:
    """Waveform peaks + quantised log-mel (before/after) + VAD/diarization timelines."""
    job = _job(request, job_id)
    return await run_in_threadpool(_visuals, job, width, n_mels, max_frames)


@router.post("/probe", response_model=CodecInfo)
async def probe(
    file: Annotated[UploadFile, File()],
    codec: Annotated[str | None, Form()] = None,
    sample_rate: Annotated[int | None, Form()] = None,
) -> CodecInfo:
    """Codec / container / rate detection only (no decoding beyond headers + heuristics)."""
    data = await _read_upload(file)
    try:
        return await run_in_threadpool(detect, data, file.filename, _hints(codec, sample_rate))
    except CodecError as e:
        raise HTTPException(415, str(e)) from e


@router.post("/transcode")
async def transcode(
    request: Request,
    file: Annotated[UploadFile, File()],
    preset: Annotated[str, Form()] = "wav_16k_pcm16",
    codec: Annotated[str | None, Form()] = None,
    sample_rate: Annotated[int | None, Form()] = None,
) -> Response:
    """Any input → any export preset, no enhancement (e.g. WebM/Opus → G.711 μ-law 8 kHz)."""
    if preset not in EXPORT_PRESETS:
        raise HTTPException(422, f"unknown preset; choose from {sorted(EXPORT_PRESETS)}")
    data = await _read_upload(file)
    hints = _hints(codec, sample_rate)

    def work() -> tuple[CodecInfo, ExportResult]:
        res = ingest(data, file.filename, hints)
        return res.info, export(res.native, EXPORT_PRESETS[preset])

    async with _sem(request):
        try:
            info, out = await run_in_threadpool(work)
        except CodecError as e:
            raise HTTPException(415, str(e)) from e
    stem = PurePath(file.filename or "audio").stem
    return Response(
        out.data,
        media_type=out.mime_type,
        headers={
            "Content-Disposition": f'attachment; filename="{stem}.{out.extension}"',
            "X-Input-Codec": info.badge.encode("ascii", "replace").decode(),
        },
    )


@router.get("/presets")
async def presets() -> dict:
    return {name: spec.model_dump(mode="json") for name, spec in EXPORT_PRESETS.items()}
