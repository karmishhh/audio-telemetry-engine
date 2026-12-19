# syntax=docker/dockerfile:1.7
# ---------- ui: build the Audio Telemetry Studio (React + Vite) ----------
FROM node:26-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---------- builder: resolve deps into a venv with uv ----------
FROM python:3.11-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# Default image is PyTorch-free: GTCRN (ONNX) + RNNoise + sherpa-onnx diarization.
ARG EXTRAS="api,rnnoise,diar-onnx"
# DeepFilterNet3 pulls PyTorch; install CPU-only wheels (the default Linux wheel bundles CUDA).
ARG WITH_DFN=false
RUN uv venv /opt/venv && \
    VIRTUAL_ENV=/opt/venv uv pip install --no-cache ".[${EXTRAS}]" && \
    if [ "$WITH_DFN" = "true" ]; then \
      VIRTUAL_ENV=/opt/venv uv pip install --no-cache \
        --index-url https://download.pytorch.org/whl/cpu torch torchaudio && \
      VIRTUAL_ENV=/opt/venv uv pip install --no-cache deepfilternet; \
    fi

# ---------- models: fetched + sha256-verified at build time so containers start warm ----------
FROM python:3.11-slim AS models
WORKDIR /app
COPY scripts/download_models.py scripts/
RUN python scripts/download_models.py

# ---------- runtime ----------
FROM python:3.11-slim AS runtime
# soundfile/PyAV wheels bundle libsndfile + libav, so these are optional. libsndfile1 is the
# system fallback; the ffmpeg CLI is only for debugging (ffprobe) and adds ~250 MB.
ARG INSTALL_FFMPEG_CLI=false
ARG WITH_DFN=false
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && if [ "$INSTALL_FFMPEG_CLI" = "true" ]; then apt-get install -y --no-install-recommends ffmpeg; fi \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1000 ate
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --from=models /app/models ./models
COPY models/gender ./models/gender
COPY --from=ui /ui/dist ./ui
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    ATE_MODELS_DIR=/app/models \
    ATE_LOG_JSON=true \
    ATE_UI_DIR=/app/ui \
    XDG_CACHE_HOME=/app/.cache
# Bake DeepFilterNet3 weights into the image (otherwise fetched on first request).
RUN if [ "$WITH_DFN" = "true" ]; then \
      python -c "from audio_telemetry.processors.enhancer import get_enhancer; get_enhancer('deepfilternet3')"; \
    fi && mkdir -p /app/.cache && chown -R ate /app/.cache
USER ate
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz').status==200 else 1)"
CMD ["uvicorn", "audio_telemetry.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
