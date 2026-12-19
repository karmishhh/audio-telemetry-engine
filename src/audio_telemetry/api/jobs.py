"""In-memory job store (LRU + TTL) holding reports and audio for the UI to fetch.

Deliberately process-local: run **one** uvicorn worker per container (threads handle
concurrency; ONNX Runtime / NumPy release the GIL) and scale with replicas behind sticky
routing — or swap this class for Redis/S3 without touching the routes.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Literal

from audio_telemetry.core.audio import AudioSignal

JobKind = Literal["batch", "stream"]


@dataclass
class Job:
    kind: JobKind
    report: dict
    signals: dict[str, AudioSignal]  # "original", "enhanced"
    filename: str = "audio"
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    created: float = field(default_factory=time.time)


class JobStore:
    def __init__(self, max_jobs: int = 50, ttl_s: float = 1_800) -> None:
        self.max_jobs, self.ttl_s = max_jobs, ttl_s
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = threading.Lock()

    def _evict(self) -> None:
        now = time.time()
        for jid in [j for j, job in self._jobs.items() if now - job.created > self.ttl_s]:
            del self._jobs[jid]
        while len(self._jobs) > self.max_jobs:
            self._jobs.popitem(last=False)

    def put(self, job: Job) -> Job:
        with self._lock:
            self._jobs[job.id] = job
            self._evict()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            self._evict()
            job = self._jobs.get(job_id)
            if job:
                self._jobs.move_to_end(job_id)
            return job

    def delete(self, job_id: str) -> bool:
        with self._lock:
            return self._jobs.pop(job_id, None) is not None

    def monitor_reports(self) -> list[dict]:
        """List only recordings explicitly published to Monitor, without touching LRU."""
        with self._lock:
            self._evict()
            return [
                {
                    **job.report["monitor"],
                    "job_id": job.id,
                    "created": job.created,
                    "duration_s": job.signals["original"].duration_s,
                    "truncated": job.report["recording_truncated"],
                }
                for job in sorted(self._jobs.values(), key=lambda j: -j.created)
                if job.kind == "stream" and "monitor" in job.report
            ]

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)
