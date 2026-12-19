"""Pluggable speech enhancement / noise suppression (Strategy pattern).

| backend          | native SR | algorithmic latency | runtime          | streaming |
|------------------|-----------|---------------------|------------------|-----------|
| ``gtcrn``        | 16 kHz    | 32 ms (512/256 STFT)| onnxruntime only | yes       |
| ``rnnoise``      | 48 kHz    | 20 ms (10 ms frames)| C lib (ctypes)   | yes       |
| ``deepfilternet3``| 48 kHz   | 30 ms               | onnxruntime*     | yes*      |

\* with ``models/enhancers/dfn3_stream.onnx`` (``scripts/export_dfn3_onnx.py``); without
it, the PyTorch package, offline only.

Every backend runs at its *native* rate: :class:`EnhanceStage` feeds it from the decoded
native signal (so a 48 kHz upload keeps its full band for DeepFilterNet), then resamples
the result back to the working rate for downstream stages. Only one enhancer may be in a
pipeline (``exclusive_group = "enhancer"``) — stacking denoisers compounds artifacts.
"""

from __future__ import annotations

import sys
import threading
import time
import types
from abc import ABC, abstractmethod
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import ClassVar

import numpy as np

from audio_telemetry.config import get_settings
from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.core.pipeline import PipelineContext, Stage
from audio_telemetry.schemas import EnhancementInfo, EnhancerName


class EnhancerUnavailable(RuntimeError):
    pass


class EnhancerStream(ABC):
    """Stateful chunk processor at the enhancer's native rate. Output lags input."""

    @abstractmethod
    def process(self, chunk: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def flush(self) -> np.ndarray: ...


class Enhancer(ABC):
    name: ClassVar[EnhancerName]
    sample_rate: ClassVar[int]
    algorithmic_latency_ms: ClassVar[float]
    stream_delay_samples: ClassVar[int] = 0  # how far stream() output lags its input
    supports_streaming: ClassVar[bool] = True

    @classmethod
    @abstractmethod
    def availability(cls) -> tuple[bool, str]:
        """``(available, reason)`` without loading the model."""

    @abstractmethod
    def enhance(self, x: np.ndarray) -> np.ndarray:
        """Offline: mono float32 at ``sample_rate`` in, same length out."""

    def stream(self) -> EnhancerStream:
        raise NotImplementedError(f"{self.name} does not support streaming")

    @classmethod
    def can_stream(cls) -> bool:
        """Whether ``stream()`` works here (DeepFilterNet3 needs its ONNX export)."""
        return cls.supports_streaming

    def warmup(self) -> None:
        """Run 0.5 s of silence once (first-call allocations, PyTorch kernel selection)."""
        if not getattr(self, "_warm", False):
            self.enhance(np.zeros(self.sample_rate // 2, np.float32))
            self._warm = True


# ======================================================================== GTCRN (ONNX)


class _GTCRNStream(EnhancerStream):
    N_FFT, HOP = 512, 256

    def __init__(self, session) -> None:  # noqa: ANN001
        self.sess = session
        self.window = np.sqrt(np.hanning(self.N_FFT + 1)[:-1]).astype(np.float32)  # periodic
        self.conv = np.zeros((2, 1, 16, 16, 33), np.float32)
        self.tra = np.zeros((2, 3, 1, 1, 16), np.float32)
        self.inter = np.zeros((2, 1, 33, 16), np.float32)
        self.inbuf = np.zeros(self.HOP, np.float32)  # previous half-frame
        self.pending = np.zeros(0, np.float32)
        self.ola = np.zeros(self.HOP, np.float32)  # tail of previous synthesis frame

    def _frame(self, frame: np.ndarray) -> np.ndarray:
        spec = np.fft.rfft(frame * self.window)
        mix = np.stack([spec.real, spec.imag], axis=-1).astype(np.float32)[None, :, None, :]
        enh, self.conv, self.tra, self.inter = self.sess.run(
            None,
            {"mix": mix, "conv_cache": self.conv, "tra_cache": self.tra,
             "inter_cache": self.inter},
        )  # fmt: skip
        e = enh[0, :, 0, :]
        out = np.fft.irfft(e[:, 0] + 1j * e[:, 1], n=self.N_FFT).astype(np.float32) * self.window
        ready = self.ola + out[: self.HOP]
        self.ola = out[self.HOP :]
        return ready

    def process(self, chunk: np.ndarray) -> np.ndarray:
        self.pending = np.concatenate([self.pending, chunk.astype(np.float32, copy=False)])
        outs = []
        while self.pending.size >= self.HOP:
            hop, self.pending = self.pending[: self.HOP], self.pending[self.HOP :]
            frame = np.concatenate([self.inbuf, hop])
            self.inbuf = hop
            outs.append(self._frame(frame))
        return np.concatenate(outs) if outs else np.zeros(0, np.float32)

    def flush(self) -> np.ndarray:
        pad = (-self.pending.size) % self.HOP + self.HOP
        return self.process(np.zeros(pad, np.float32))


class GTCRNEnhancer(Enhancer):
    """GTCRN (ICASSP'24): ~48K params, 33 MMACs/s — streaming ONNX, zero PyTorch."""

    name = "gtcrn"
    sample_rate = 16_000
    algorithmic_latency_ms = 32.0
    stream_delay_samples = _GTCRNStream.HOP

    @staticmethod
    def model_path() -> Path:
        return get_settings().models_dir / "enhancers" / "gtcrn_simple.onnx"

    @classmethod
    def availability(cls) -> tuple[bool, str]:
        p = cls.model_path()
        return (True, "") if p.exists() else (False, f"missing {p} (run download_models.py)")

    def __init__(self) -> None:
        ok, why = self.availability()
        if not ok:
            raise EnhancerUnavailable(why)
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1  # one 16 ms frame at a time: latency-bound, not FLOP-bound
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(
            str(self.model_path()), opts, providers=["CPUExecutionProvider"]
        )
        self._lock = threading.Lock()

    def stream(self) -> EnhancerStream:
        return _GTCRNStream(self._sess)

    def enhance(self, x: np.ndarray) -> np.ndarray:
        s = self.stream()
        # One hop of leading context, as the first analysis frame needs a previous half-frame.
        y = np.concatenate([s.process(x), s.flush()])
        delay = self.stream_delay_samples
        return y[delay : delay + x.size]


# ============================================================================= RNNoise


class _RNNoiseStream(EnhancerStream):
    FRAME = 480  # 10 ms @ 48 kHz

    def __init__(self, lib) -> None:  # noqa: ANN001
        import ctypes

        self._ct = ctypes
        self.lib = lib
        self.state = lib.rnnoise_create(None)
        self.pending = np.zeros(0, np.float32)
        self.out = np.zeros(self.FRAME, np.float32)
        self.vad_probs: list[float] = []

    def __del__(self) -> None:
        if getattr(self, "state", None):
            self.lib.rnnoise_destroy(self.state)
            self.state = None

    def process(self, chunk: np.ndarray) -> np.ndarray:
        self.pending = np.concatenate([self.pending, chunk.astype(np.float32, copy=False)])
        n = self.pending.size // self.FRAME
        if n == 0:
            return np.zeros(0, np.float32)
        frames = np.ascontiguousarray(self.pending[: n * self.FRAME] * 32768.0, np.float32)
        self.pending = self.pending[n * self.FRAME :]
        out = np.empty_like(frames)
        fptr = self._ct.POINTER(self._ct.c_float)
        for i in range(n):
            src = frames[i * self.FRAME : (i + 1) * self.FRAME]
            dst = out[i * self.FRAME : (i + 1) * self.FRAME]
            p = self.lib.rnnoise_process_frame(
                self.state, dst.ctypes.data_as(fptr), src.ctypes.data_as(fptr)
            )
            self.vad_probs.append(float(p))
        return out / 32768.0

    def flush(self) -> np.ndarray:
        pad = (-self.pending.size) % self.FRAME + self.FRAME
        return self.process(np.zeros(pad, np.float32))


class RNNoiseEnhancer(Enhancer):
    """Xiph RNNoise: tiny GRU on 22 Bark bands + pitch filter. Fastest; best on steady noise."""

    name = "rnnoise"
    sample_rate = 48_000
    algorithmic_latency_ms = 20.0  # 10 ms frame + 10 ms look-ahead (the 960-sample delay)
    #: Output lags input by two 10 ms frames (window overlap + pitch look-ahead); measured by
    #: cross-correlation and locked in by ``test_enhancers_are_time_aligned``.
    DELAY_SAMPLES = 960
    stream_delay_samples = DELAY_SAMPLES

    @classmethod
    def availability(cls) -> tuple[bool, str]:
        try:
            import pyrnnoise.rnnoise  # noqa: F401
        except Exception as e:  # noqa: BLE001
            return False, f"pyrnnoise not importable ({e}); pip install '.[rnnoise]'"
        return True, ""

    def __init__(self) -> None:
        ok, why = self.availability()
        if not ok:
            raise EnhancerUnavailable(why)
        from pyrnnoise.rnnoise import lib

        self._lib = lib

    def stream(self) -> _RNNoiseStream:
        return _RNNoiseStream(self._lib)

    def enhance(self, x: np.ndarray) -> np.ndarray:
        s = self.stream()
        tail = np.zeros(self.DELAY_SAMPLES, np.float32)  # push the delayed tail out
        y = np.concatenate([s.process(x), s.process(tail), s.flush()])
        return y[self.DELAY_SAMPLES : self.DELAY_SAMPLES + x.size]


# ====================================================================== DeepFilterNet3


@contextmanager
def _quiet_stderr():  # noqa: ANN202
    import os

    fd = sys.stderr.fileno()
    saved = os.dup(fd)
    with open(os.devnull, "w") as devnull:
        os.dup2(devnull.fileno(), fd)
        try:
            yield
        finally:
            os.dup2(saved, fd)
            os.close(saved)


def _shim_torchaudio_backend() -> None:
    """deepfilternet 0.5.6 imports ``torchaudio.backend.common.AudioMetaData`` (removed in
    torchaudio 2.2+) only for type hints in its file-I/O helpers, which we don't use."""
    if "torchaudio.backend.common" in sys.modules:
        return
    try:
        import torchaudio.backend.common  # noqa: F401
    except ImportError:
        backend = types.ModuleType("torchaudio.backend")
        common = types.ModuleType("torchaudio.backend.common")
        common.AudioMetaData = type("AudioMetaData", (), {})  # type: ignore[attr-defined]
        backend.common = common  # type: ignore[attr-defined]
        sys.modules["torchaudio.backend"] = backend
        sys.modules["torchaudio.backend.common"] = common


class _LevelledStream(EnhancerStream):
    """Live version of DeepFilterNet3's quiet-input boost (see ``input_gain``).

    Offline, the boost comes from the loudest 5 % of the whole file. Live, it comes from
    the loudest 5 % of the last few seconds: the gain rises slowly (so a pause doesn't pump
    the room noise up) and drops at once if a frame would come out hot. Each output hop is
    divided by the gain its input hop got, so the level that comes out is the level that
    went in.
    """

    HOP = 480  # 10 ms @ 48 kHz
    WINDOW = 500  # 5 s of hop powers
    RISE_DB = 0.1  # per hop: 10 dB/s

    def __init__(self, inner, target_db: float, max_db: float, delay: int) -> None:  # noqa: ANN001
        from collections import deque

        self.inner, self.target, self.max = inner, target_db, max_db
        self.powers: deque[float] = deque(maxlen=self.WINDOW)
        self.gain_db = 0.0
        self.gains: deque[float] = deque([1.0] * (delay // self.HOP))  # gains of hops in flight
        self.pending = np.zeros(0, np.float32)

    def _gain_db(self, hop: np.ndarray) -> float:
        p = float(np.mean(hop.astype(np.float64) ** 2)) + 1e-12
        self.powers.append(p)
        level = 10 * np.log10(np.percentile(self.powers, 95) + 1e-12)
        want = min(self.max, max(0.0, self.target - level))
        hot = self.target + 10 - 10 * np.log10(p)  # don't push this hop past −10 dBFS
        self.gain_db = min(want, self.gain_db + self.RISE_DB, max(0.0, hot))
        return self.gain_db

    def process(self, chunk: np.ndarray) -> np.ndarray:
        self.pending = np.concatenate([self.pending, chunk.astype(np.float32, copy=False)])
        outs = []
        while self.pending.size >= self.HOP:
            hop, self.pending = self.pending[: self.HOP], self.pending[self.HOP :]
            g = float(10 ** (self._gain_db(hop) / 20))
            self.gains.append(g)
            y = self.inner.process(hop * g)
            outs.append(y / self.gains.popleft())
        return np.concatenate(outs) if outs else np.zeros(0, np.float32)

    def flush(self) -> np.ndarray:
        if self.pending.size:  # last partial hop: same gain as the hop before it
            g = float(10 ** (self.gain_db / 20))
            self.inner.process(self.pending * g)
            self.gains.append(g)
            self.pending = np.zeros(0, np.float32)
        y = self.inner.flush()
        n = y.size // self.HOP
        for i in range(n):
            g = self.gains.popleft() if self.gains else 1.0
            y[i * self.HOP : (i + 1) * self.HOP] /= g
        return y


class DeepFilterNet3Enhancer(Enhancer):
    """DeepFilterNet3: ERB-gain + deep-filtering two-stage model. Best on non-stationary noise.

    Runs as a one-frame ONNX graph (:mod:`.dfn3_stream`, torch-free, streams live) when
    ``models/enhancers/dfn3_stream.onnx`` exists; otherwise falls back to the PyTorch
    package, which is offline-only. Make the ONNX file once with
    ``scripts/export_dfn3_onnx.py``. The two agree to 63 dB SNR.
    """

    name = "deepfilternet3"
    sample_rate = 48_000
    algorithmic_latency_ms = 30.0  # 10 ms STFT overlap + 2 × 10 ms look-ahead
    stream_delay_samples = 1440

    @staticmethod
    def onnx_path() -> Path:
        return get_settings().models_dir / "enhancers" / "dfn3_stream.onnx"

    @classmethod
    def can_stream(cls) -> bool:
        return cls.onnx_path().exists()

    @classmethod
    def availability(cls) -> tuple[bool, str]:
        import importlib.util

        if cls.can_stream():
            return True, ""
        missing = [m for m in ("torch", "df") if importlib.util.find_spec(m) is None]
        if missing:
            return False, (f"missing {cls.onnx_path()} (scripts/export_dfn3_onnx.py) "
                           f"or {missing} (pip install '.[dfn]')")  # fmt: skip
        return True, ""

    def __init__(self, atten_lim_db: float | None = None, backend: str | None = None) -> None:
        ok, why = self.availability()
        if not ok:
            raise EnhancerUnavailable(why)
        self.backend = backend or ("onnx" if self.can_stream() else "torch")
        if self.backend == "onnx":
            from audio_telemetry.processors import dfn3_stream

            self._onnx = dfn3_stream.load(self.onnx_path())
            return
        _shim_torchaudio_backend()
        import torch
        from df.enhance import enhance, init_df

        self._torch, self._enhance = torch, enhance
        model_dir = get_settings().models_dir / "deepfilternet" / "DeepFilterNet3"
        kwargs = {"model_base_dir": str(model_dir)} if model_dir.exists() else {}
        with _quiet_stderr():  # init_df shells out to `git` and prints "fatal: ..." outside a repo
            self._model, self._state, _ = init_df(log_level="ERROR", **kwargs)
        self._atten = atten_lim_db
        torch.set_num_threads(get_settings().onnx_threads)

    #: DFN3 treats quiet speech as noise: on far-field AMI meetings at −38…−45 dB it erased
    #: most speech (VAD error 34–49 % vs 12–28 % raw). Boosting the input so its loud frames
    #: sit at −20 dBFS fixed that (11–22 %), and the output is scaled back to the input level.
    TARGET_LEVEL_DB = -20.0
    MAX_BOOST_DB = 30.0  # don't blow up near-silence

    def input_gain(self, x: np.ndarray) -> float:
        """Linear boost (≥ 1) applied before the model and undone after it."""
        hop = self.sample_rate // 100
        n = x.size // hop
        if n == 0:
            return 1.0
        power = np.mean(x[: n * hop].astype(np.float64).reshape(n, hop) ** 2, axis=1)
        level = 10 * np.log10(np.percentile(power, 95) + 1e-12)
        boost = min(self.MAX_BOOST_DB, max(0.0, self.TARGET_LEVEL_DB - level))
        return float(10 ** (boost / 20))

    def _raw_stream(self) -> EnhancerStream:
        from audio_telemetry.processors.dfn3_stream import DFN3Stream

        if self.backend != "onnx":
            raise NotImplementedError("deepfilternet3 streams only with the ONNX export")
        return DFN3Stream(*self._onnx)

    def stream(self) -> EnhancerStream:
        return _LevelledStream(self._raw_stream(), self.TARGET_LEVEL_DB, self.MAX_BOOST_DB,
                               self.stream_delay_samples)  # fmt: skip

    def enhance(self, x: np.ndarray) -> np.ndarray:
        gain = self.input_gain(x)
        if self.backend == "onnx":
            s, d = self._raw_stream(), self.stream_delay_samples
            y = np.concatenate([s.process(x * gain), s.flush()])[d : d + x.size]
            return y.astype(np.float32) / gain
        audio = self._torch.from_numpy((x * gain)[None, :].astype(np.float32))
        with self._torch.inference_mode():
            y = self._enhance(self._model, self._state, audio, atten_lim_db=self._atten)
        return y[0].numpy()[: x.size] / gain


# ============================================================================ Registry

ENHANCERS: dict[str, type[Enhancer]] = {
    "gtcrn": GTCRNEnhancer,
    "rnnoise": RNNoiseEnhancer,
    "deepfilternet3": DeepFilterNet3Enhancer,
}


def available_enhancers() -> dict[str, dict[str, object]]:
    out = {}
    for name, cls in ENHANCERS.items():
        ok, why = cls.availability()
        out[name] = {
            "available": ok,
            "reason": why,
            "sample_rate": cls.sample_rate,
            "algorithmic_latency_ms": cls.algorithmic_latency_ms,
            "streaming": cls.can_stream(),
        }
    return out


@cache
def get_enhancer(name: str) -> Enhancer:
    """Process-wide singleton per backend (model weights load once)."""
    if name not in ENHANCERS:
        raise ValueError(f"unknown enhancer {name!r}; choose from {sorted(ENHANCERS)}")
    return ENHANCERS[name]()


def blend(wet: np.ndarray, dry: np.ndarray, mix: float) -> np.ndarray:
    """Dry/wet mix of time-aligned signals: ``mix·wet + (1−mix)·dry``."""
    if mix >= 1.0:
        return wet
    n = min(wet.size, dry.size)
    return (mix * wet[:n] + (1.0 - mix) * dry[:n]).astype(np.float32)


def run_enhancer(
    name: str, signal: AudioSignal, mix: float = 1.0
) -> tuple[AudioSignal, EnhancementInfo]:
    enh = get_enhancer(name)
    x = signal.standardize(enh.sample_rate)
    t0 = time.perf_counter()
    y = np.clip(enh.enhance(x.samples), -1.0, 1.0).astype(np.float32)
    y = blend(y, x.samples, mix)
    ms = (time.perf_counter() - t0) * 1000
    notes = []
    if mix < 1.0:
        notes.append(
            f"Dry/wet mix {mix:g}: {mix * 100:.0f}% enhanced + {(1 - mix) * 100:.0f}% raw."
        )
    if signal.sample_rate < enh.sample_rate:
        notes.append(
            f"Input is {signal.sample_rate} Hz; upsampled to {enh.sample_rate} Hz for "
            f"{name} (no new bandwidth is created)."
        )
    info = EnhancementInfo(
        backend=enh.name,
        sample_rate=enh.sample_rate,
        algorithmic_latency_ms=enh.algorithmic_latency_ms,
        processing_ms=round(ms, 2),
        rtf=round(ms / 1000 / max(x.duration_s, 1e-9), 4),
        notes=notes,
        mix=mix,
    )
    return AudioSignal(y, enh.sample_rate), info


class EnhanceStage(Stage):
    """``native_signal`` → ``enhanced_signal`` (native model rate) + ``signal`` (working rate).

    ``backend="auto"`` asks the ASR-aware router (:mod:`.router`) to pick the backend — or
    none — from the ``quality_pre`` diagnostics, and records why in ``enhancement.routing``.
    """

    requires = ("native_signal", "signal")
    provides = ("enhanced_signal", "signal", "enhancement")
    exclusive_group = "enhancer"

    def __init__(self, backend: str, *, mix: float = 1.0, enabled: bool = True) -> None:
        super().__init__(enabled=enabled and backend != "none")
        self.backend = backend
        self.mix = mix
        self.name = f"enhance_{backend}"
        if backend == "auto":
            self.requires = ("native_signal", "signal", "quality_pre")

    def prepare(self) -> None:
        if self.backend == "auto":
            from audio_telemetry.processors.router import get_router

            get_router()
            return
        get_enhancer(self.backend).warmup()

    def _route(self, ctx: PipelineContext) -> tuple[str, dict]:
        from audio_telemetry.processors.router import features_from_report, get_router

        router = get_router()
        if router is None:
            reason = "router model not installed (scripts/train_router.py)"
            return "none", {"requested": "auto", "chosen": "none", "reason": reason}
        available = {n for n, c in available_enhancers().items() if c["available"]}
        decision = router.decide(features_from_report(ctx["quality_pre"]), available)
        return decision.enhancer, decision.as_dict()

    def process(self, ctx: PipelineContext) -> None:
        working_sr = ctx["signal"].sample_rate
        backend, routing = self.backend, None
        if backend == "auto":
            backend, routing = self._route(ctx)
            if backend == "none":
                ctx["enhancement"] = EnhancementInfo(
                    backend="none", sample_rate=working_sr, algorithmic_latency_ms=0.0,
                    processing_ms=0.0, rtf=0.0, notes=["router: " + routing["reason"]],
                    routing=routing,
                )  # fmt: skip
                return
        enhanced, info = run_enhancer(backend, ctx["native_signal"], self.mix)
        if routing is not None:
            info = info.model_copy(update={"routing": routing})
        ctx["enhanced_signal"] = enhanced
        ctx["enhancement"] = info
        ctx["signal"] = enhanced.standardize(working_sr)
