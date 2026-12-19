"""Runtime configuration (env-driven, prefix ``ATE_``)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ATE_", env_file=".env", extra="ignore")

    log_level: str = "INFO"
    log_json: bool = True

    models_dir: Path = Field(default=Path("models"), description="Where ONNX weights live.")

    # Canonical internal working format. 16 kHz suits ASR/VAD/DNSMOS/RNNoise-resampled paths;
    # DeepFilterNet3 natively runs at 48 kHz and will request that rate in Phase 2.
    working_sample_rate: int = 16_000

    # Defaults applied to headerless streams when the caller gives no hint.
    default_g711_sample_rate: int = 8_000
    default_raw_pcm_sample_rate: int = 16_000

    max_upload_mb: int = 100
    dnsmos_enabled: bool = True
    dnsmos_max_windows: int = 20  # cap DNSMOS windows on long files to bound latency
    # The reference implementation hops 1 s over 9.01 s windows (~9x overlap). 4.5 s halves
    # the overlap at a fraction of the cost; set 1.0 to reproduce official numbers exactly.
    dnsmos_hop_s: float = 4.5
    # Speaker count estimation (sherpa-onnx, count not given). Agglomerative-clustering
    # distance threshold (higher → fewer speakers), then a second pass that merges clusters
    # whose mean voice embeddings are this similar (cosine) and folds clusters holding less
    # than this share of the speech into their nearest one. Tuned on LibriSpeech dev-clean
    # and AMI (leave one meeting series out): AMI DER 69 → 26 %, extra speakers +116 → +4.
    diarization_threshold: float = 0.9
    diarization_merge_similarity: float = 0.75
    diarization_min_cluster_share: float = 0.02
    # Fuse the TitaNet gender probe with pitch. Off: the probe was trained on LibriSpeech
    # read speech and fails out of domain (AMI meetings: calls 83-91 % of men "female";
    # pitch alone is right on 57/63 clips vs 30/63 fused; scripts/gender_ami.py).
    gender_embedding: bool = False
    sortformer_model: str = "nvidia/diar_sortformer_4spk-v1"
    # --- service (Phase 3) ---
    # Built Audio Telemetry Studio (frontend/dist); served at "/" when present.
    ui_dir: Path | None = Path("frontend/dist")
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    max_jobs: int = 50  # in-memory job store (LRU); results expire after job_ttl_s
    job_ttl_s: int = 1_800
    # Batch jobs run in a process pool so they cannot GIL-starve live streams.
    batch_executor: Literal["process", "thread"] = "process"
    max_concurrent_jobs: int = Field(default_factory=lambda: max(1, (os.cpu_count() or 2) // 4))
    max_streams: int = 8
    monitor_history_s: int = Field(0, ge=0, le=3600)  # opt-in numeric review, no audio
    max_stream_record_s: int = 300  # per-session recording cap for the final report
    warmup_enhancers: list[str] = ["gtcrn", "rnnoise"]
    warmup_diarization: bool = True
    onnx_threads: int = Field(default_factory=lambda: min(4, os.cpu_count() or 1))


@lru_cache
def get_settings() -> Settings:
    return Settings()
