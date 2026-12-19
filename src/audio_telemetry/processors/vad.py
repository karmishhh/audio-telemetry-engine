"""Voice activity detection with Silero VAD v5 (ONNX, ~2 MB, no PyTorch).

:class:`SileroVADStream` is stateful and chunk-agnostic, so the same code path serves both
offline files and the WebSocket microphone stream (push arbitrary-size chunks, get
per-window probabilities back). :func:`probabilities_to_segments` reproduces Silero's
``get_speech_timestamps`` hysteresis (threshold / threshold−0.15, min speech/silence, pad).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from audio_telemetry.config import get_settings
from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.core.pipeline import PipelineContext, Stage
from audio_telemetry.schemas import SpeechSegment, VADResult

_WINDOW = {16_000: 512, 8_000: 256}
_CONTEXT = {16_000: 64, 8_000: 32}


class _SessionCache:
    _lock = threading.Lock()
    _sessions: dict[str, object] = {}

    @classmethod
    def get(cls, path: Path):  # noqa: ANN206
        key = str(path)
        with cls._lock:
            if key not in cls._sessions:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1  # tiny sequential RNN: threads only add overhead
                opts.inter_op_num_threads = 1
                cls._sessions[key] = ort.InferenceSession(
                    key, opts, providers=["CPUExecutionProvider"]
                )
            return cls._sessions[key]


def default_model_path() -> Path:
    return get_settings().models_dir / "vad" / "silero_vad.onnx"


class SileroVADStream:
    """Push audio of any length; receive one speech probability per 32 ms (16 kHz) window."""

    def __init__(self, sample_rate: int = 16_000, model_path: Path | None = None) -> None:
        if sample_rate not in _WINDOW:
            raise ValueError("Silero VAD supports 8 kHz and 16 kHz")
        self.sample_rate = sample_rate
        self.window = _WINDOW[sample_rate]
        self.hop_s = self.window / sample_rate
        self._sess = _SessionCache.get(model_path or default_model_path())
        self._sr = np.array(sample_rate, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT[self.sample_rate]), dtype=np.float32)
        self._buffer = np.zeros(0, dtype=np.float32)

    def push(self, samples: np.ndarray) -> np.ndarray:
        self._buffer = np.concatenate([self._buffer, samples.astype(np.float32, copy=False)])
        n = self._buffer.size // self.window
        probs = np.empty(n, dtype=np.float32)
        for i in range(n):
            chunk = self._buffer[i * self.window : (i + 1) * self.window][np.newaxis, :]
            x = np.concatenate([self._context, chunk], axis=1)
            out, self._state = self._sess.run(
                None, {"input": x, "state": self._state, "sr": self._sr}
            )
            self._context = x[:, -self._context.shape[1] :]
            probs[i] = out[0, 0]
        self._buffer = self._buffer[n * self.window :]
        return probs


@dataclass(frozen=True)
class VADParams:
    threshold: float = 0.5
    min_speech_s: float = 0.25
    min_silence_s: float = 0.10
    speech_pad_s: float = 0.03


def probabilities_to_segments(
    probs: np.ndarray, hop_s: float, duration_s: float, p: VADParams = VADParams()
) -> list[SpeechSegment]:
    neg = max(p.threshold - 0.15, 0.01)
    raw: list[tuple[float, float]] = []
    triggered, start, temp_end = False, 0.0, None
    for i, prob in enumerate(probs):
        t = i * hop_s
        if prob >= p.threshold:
            temp_end = None
            if not triggered:
                triggered, start = True, t
        elif prob < neg and triggered:
            if temp_end is None:
                temp_end = t
            if t + hop_s - temp_end >= p.min_silence_s:
                if temp_end - start >= p.min_speech_s:
                    raw.append((start, temp_end))
                triggered, temp_end = False, None
    if triggered and duration_s - start >= p.min_speech_s:
        raw.append((start, duration_s))

    padded: list[list[float]] = []
    for s, e in raw:
        s, e = max(0.0, s - p.speech_pad_s), min(duration_s, e + p.speech_pad_s)
        if padded and s <= padded[-1][1]:
            padded[-1][1] = max(padded[-1][1], e)
        else:
            padded.append([s, e])
    return [SpeechSegment(start_s=round(s, 3), end_s=round(e, 3)) for s, e in padded]


def run_vad(
    signal: AudioSignal, params: VADParams = VADParams(), keep_probs: bool = True
) -> VADResult:
    sig = signal.to_mono()
    if sig.sample_rate not in _WINDOW:
        sig = sig.resample(16_000)
    stream = SileroVADStream(sig.sample_rate)
    probs = stream.push(sig.samples)
    segments = probabilities_to_segments(probs, stream.hop_s, sig.duration_s, params)
    speech = sum(s.end_s - s.start_s for s in segments)
    return VADResult(
        threshold=params.threshold,
        segments=segments,
        speech_s=round(speech, 3),
        speech_ratio=round(speech / sig.duration_s, 4) if sig.duration_s else 0.0,
        frame_hop_s=stream.hop_s,
        probabilities=[round(float(x), 3) for x in probs] if keep_probs else [],
    )


def speech_mask(segments: list[SpeechSegment], n: int, sr: int) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    for s in segments:
        mask[int(s.start_s * sr) : int(s.end_s * sr)] = True
    return mask


class VADStage(Stage):
    """``signal`` → ``vad``; with ``strip=True`` also ``speech_signal`` (dead air removed)."""

    name = "vad"
    requires = ("signal",)
    provides = ("vad", "speech_signal")

    def __init__(self, params: VADParams = VADParams(), *, strip: bool = False, enabled=True):
        super().__init__(enabled=enabled)
        self.params, self.strip = params, strip

    def prepare(self) -> None:
        _SessionCache.get(default_model_path())

    def process(self, ctx: PipelineContext) -> None:
        sig: AudioSignal = ctx["signal"]
        result = run_vad(sig, self.params)
        ctx["vad"] = result
        if self.strip and result.segments:
            mask = speech_mask(result.segments, sig.num_frames, sig.sample_rate)
            ctx["speech_signal"] = AudioSignal(sig.samples[mask], sig.sample_rate)
        else:
            ctx["speech_signal"] = sig


class OnlineSegmenter:
    """Incremental version of :func:`probabilities_to_segments` emitting live events.

    ``speech_start`` fires once speech has lasted ``min_speech_s`` (back-dated to the true
    onset), so the UI never flashes for a cough; ``speech_end`` fires after
    ``min_silence_s`` of non-speech. Padding is applied only in the offline pass.
    """

    def __init__(self, hop_s: float, params: VADParams = VADParams()) -> None:
        self.hop_s, self.p = hop_s, params
        self.neg = max(params.threshold - 0.15, 0.01)
        self.index = 0
        self.triggered = False
        self.announced = False
        self.start = 0.0
        self.temp_end: float | None = None

    @property
    def in_speech(self) -> bool:
        return self.announced

    def push(self, probs: np.ndarray) -> list[dict]:
        events: list[dict] = []
        for prob in probs:
            t = self.index * self.hop_s
            self.index += 1
            if prob >= self.p.threshold:
                self.temp_end = None
                if not self.triggered:
                    self.triggered, self.start = True, t
            elif prob < self.neg and self.triggered:
                if self.temp_end is None:
                    self.temp_end = t
                if t + self.hop_s - self.temp_end >= self.p.min_silence_s:
                    if self.announced:
                        events.append({"type": "vad", "event": "speech_end",
                                       "t_s": round(self.temp_end, 3)})  # fmt: skip
                    self.triggered = self.announced = False
                    self.temp_end = None
            if (
                self.triggered
                and not self.announced
                and t + self.hop_s - self.start >= (self.p.min_speech_s)
            ):
                self.announced = True
                events.append({"type": "vad", "event": "speech_start", "t_s": round(self.start, 3)})
        return events
