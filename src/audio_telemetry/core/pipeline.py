"""Chainable, self-validating processing pipeline.

Each :class:`Stage` declares which context artifacts it ``requires`` and ``provides``.
:class:`Pipeline` validates that wiring at build time (a lightweight DAG check over an
ordered chain), enforces *exclusive groups* (e.g. only one speech enhancer may run, which
prevents stacking DeepFilterNet on top of RNNoise), and times every stage.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from audio_telemetry.logs import get_logger
from audio_telemetry.schemas import PipelineTelemetry, StageTiming

log = get_logger(__name__)


class PipelineConfigError(ValueError):
    pass


@dataclass
class PipelineContext:
    """Mutable bag of artifacts passed down the chain (``raw_bytes``, ``signal``, ...)."""

    artifacts: dict[str, Any] = field(default_factory=dict)
    timings: list[StageTiming] = field(default_factory=list)

    def __getitem__(self, key: str) -> Any:
        return self.artifacts[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.artifacts[key] = value

    def __contains__(self, key: object) -> bool:
        return key in self.artifacts

    def get(self, key: str, default: Any = None) -> Any:
        return self.artifacts.get(key, default)


class Stage(ABC):
    """A single processing step. Subclasses set ``name``/``requires``/``provides``."""

    name: str
    requires: tuple[str, ...] = ()
    provides: tuple[str, ...] = ()
    exclusive_group: str | None = None

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled

    @abstractmethod
    def process(self, ctx: PipelineContext) -> None: ...

    def prepare(self) -> None:  # noqa: B027 - optional hook, default no-op
        """Load models / sessions. Must be idempotent and cheap when already loaded.

        Called by :meth:`Pipeline.prepare` (and therefore before timing starts in
        :meth:`Pipeline.run`) so cold-start cost is reported as ``setup_ms`` rather than
        polluting per-stage latency and RTF. A server calls it once at startup.
        """

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name} enabled={self.enabled}>"


class Pipeline:
    def __init__(self, stages: Sequence[Stage], *, initial: Iterable[str] = ("raw_bytes",)):
        self.stages = list(stages)
        self._validate(set(initial))

    def _validate(self, available: set[str]) -> None:
        groups: dict[str, str] = {}
        for stage in self.stages:
            if not stage.enabled:
                continue
            if stage.exclusive_group:
                if stage.exclusive_group in groups:
                    raise PipelineConfigError(
                        f"Stages {groups[stage.exclusive_group]!r} and {stage.name!r} share "
                        f"exclusive group {stage.exclusive_group!r}; enable only one."
                    )
                groups[stage.exclusive_group] = stage.name
            missing = [r for r in stage.requires if r not in available]
            if missing:
                raise PipelineConfigError(
                    f"Stage {stage.name!r} requires {missing} which no earlier stage provides."
                )
            available.update(stage.provides)

    def prepare(self) -> dict[str, float]:
        """Warm every enabled stage; returns per-stage setup milliseconds."""
        setup: dict[str, float] = {}
        for stage in self.stages:
            if stage.enabled:
                t0 = time.perf_counter()
                stage.prepare()
                setup[stage.name] = round((time.perf_counter() - t0) * 1000.0, 3)
        return setup

    def run(self, ctx: PipelineContext | None = None, **initial: Any) -> PipelineContext:
        ctx = ctx or PipelineContext()
        ctx.artifacts.update(initial)
        setup = self.prepare()  # cold-start cost, kept out of the latency figures
        t_total = time.perf_counter()
        for stage in self.stages:
            if not stage.enabled:
                ctx.timings.append(StageTiming(stage=stage.name, ms=0.0, skipped=True))
                continue
            t0 = time.perf_counter()
            stage.process(ctx)
            ms = (time.perf_counter() - t0) * 1000.0
            ctx.timings.append(
                StageTiming(stage=stage.name, ms=round(ms, 3), setup_ms=setup.get(stage.name, 0.0))
            )
            log.debug("stage.done", extra={"stage": stage.name, "ms": round(ms, 3)})
        total_ms = (time.perf_counter() - t_total) * 1000.0

        signal = ctx.get("signal")
        duration = float(signal.duration_s) if signal is not None else 0.0
        ctx["telemetry"] = PipelineTelemetry(
            stages=ctx.timings,
            total_ms=round(total_ms, 3),
            setup_ms=round(sum(setup.values()), 3),
            audio_duration_s=duration,
        )
        return ctx
