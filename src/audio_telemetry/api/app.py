"""ASGI app: REST batch API + WebSocket streaming, warm models, structured access logs.

uvicorn audio_telemetry.api.app:app --workers 1      # one worker: see api/jobs.py
"""

from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from audio_telemetry import __version__
from audio_telemetry.api import monitor, rest, workers, ws
from audio_telemetry.api.jobs import JobStore
from audio_telemetry.config import get_settings
from audio_telemetry.core.orchestrator import build_pipeline
from audio_telemetry.logs import configure_logging, get_logger
from audio_telemetry.processors import gender
from audio_telemetry.processors.diarization import available_diarizers
from audio_telemetry.processors.diarization import resolve as resolve_diarizer
from audio_telemetry.processors.enhancer import available_enhancers
from audio_telemetry.processors.vad import _SessionCache, default_model_path
from audio_telemetry.schemas import EXPORT_PRESETS, PipelineConfig

settings = get_settings()
configure_logging(settings.log_level, settings.log_json)
log = get_logger("audio_telemetry.api")


def _warmup() -> dict[str, float]:
    """Load + warm every model the default UI paths use, so request 1 is as fast as request N."""
    timings: dict[str, float] = {}
    avail = available_enhancers()
    for name in settings.warmup_enhancers:
        if not avail.get(name, {}).get("available"):
            log.warning("warmup.skip", extra={"enhancer": name})
            continue
        cfg = PipelineConfig(enhancer=name, diarization=settings.warmup_diarization)
        for stage, ms in build_pipeline(cfg).prepare().items():
            timings[stage] = timings.get(stage, 0.0) + ms
    if default_model_path().exists():
        _SessionCache.get(default_model_path())
    return timings


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ANN201
    app.state.jobs = JobStore(settings.max_jobs, settings.job_ttl_s)
    app.state.cpu_slots = asyncio.Semaphore(settings.max_concurrent_jobs)
    app.state.batch_pool = workers.make_executor()
    app.state.monitor = monitor.Monitor()
    app.state.active_streams = 0
    app.state.ready = False
    t0 = time.perf_counter()
    loop = asyncio.get_running_loop()
    try:
        # main process: models for live streams; workers: spawn + warm their own copies
        app.state.warmup, pids = await asyncio.gather(
            run_in_threadpool(_warmup),
            asyncio.gather(*(loop.run_in_executor(app.state.batch_pool, workers.warm)
                             for _ in range(settings.max_concurrent_jobs))),
        )  # fmt: skip
        app.state.batch_workers = sorted(set(pids))
    except Exception:  # noqa: BLE001 - serve anyway; stages load lazily on first use
        log.exception("warmup.failed")
        app.state.warmup = {}
    app.state.ready = True
    log.info("startup.ready", extra={"warmup_ms": round((time.perf_counter() - t0) * 1000, 1),
                                     "batch_executor": settings.batch_executor})  # fmt: skip
    yield
    app.state.batch_pool.shutdown(wait=False, cancel_futures=True)


app = FastAPI(
    title="Audio Telemetry Engine",
    version=__version__,
    description="Pre-ASR audio conditioning & quality telemetry (REST + WebSocket).",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition", "X-Request-ID", "X-Sample-Rate", "X-Input-Codec"],
)


@app.middleware("http")
async def access_log(request: Request, call_next):  # noqa: ANN001, ANN201
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("request.error", extra={"request_id": rid, "path": request.url.path})
        return JSONResponse({"detail": "internal error", "request_id": rid}, status_code=500)
    ms = round((time.perf_counter() - t0) * 1000, 2)
    response.headers["X-Request-ID"] = rid
    log.info(
        "request",
        extra={"request_id": rid, "method": request.method, "path": request.url.path,
               "status": response.status_code, "ms": ms},
    )  # fmt: skip
    return response


app.include_router(monitor.router)
app.include_router(rest.router)
app.include_router(ws.router)


@app.get("/healthz", tags=["ops"])
def healthz() -> dict[str, str]:
    """Liveness: the process is up."""
    return {"status": "ok", "version": __version__}


@app.get("/readyz", tags=["ops"])
def readyz(request: Request) -> JSONResponse:
    """Readiness: models are loaded and warm."""
    ready = getattr(request.app.state, "ready", False)
    body = {"ready": ready, "warmup_ms": getattr(request.app.state, "warmup", {})}
    return JSONResponse(body, status_code=200 if ready else 503)


def _router_info() -> dict:
    from audio_telemetry.processors.router import get_router

    r = get_router()
    if r is None:
        return {"available": False}
    return {"available": True, "name": r.name, "features": r.features,
            "margin_pp": r.margin_pp, "meta": r.spec.get("meta", {})}  # fmt: skip


@app.get("/v1/capabilities", tags=["ops"])
def capabilities(request: Request) -> dict[str, object]:
    models = settings.models_dir
    state = request.app.state
    return {
        "version": __version__,
        "working_sample_rate": settings.working_sample_rate,
        "export_presets": sorted(EXPORT_PRESETS),
        "enhancers": available_enhancers(),
        "diarizers": available_diarizers(),
        "diarizer_auto": resolve_diarizer("auto"),
        "gender_probe": settings.gender_embedding and gender.available()[0],  # off by default
        "router": _router_info(),
        "models": {
            "dnsmos": (models / "dnsmos" / "sig_bak_ovr.onnx").exists(),
            "silero_vad": (models / "vad" / "silero_vad.onnx").exists(),
        },
        "limits": {
            "max_upload_mb": settings.max_upload_mb,
            "max_streams": settings.max_streams,
            "active_streams": getattr(state, "active_streams", 0),
            "jobs_in_store": len(state.jobs) if hasattr(state, "jobs") else 0,
            "batch_executor": settings.batch_executor,
            "batch_workers": settings.max_concurrent_jobs,
        },
    }


# The Studio UI (Phase 4) is mounted last so every API route above takes precedence.
if settings.ui_dir and (settings.ui_dir / "index.html").exists():
    app.mount("/", StaticFiles(directory=settings.ui_dir, html=True), name="ui")
    log.info("ui.mounted", extra={"ui_dir": str(settings.ui_dir)})
