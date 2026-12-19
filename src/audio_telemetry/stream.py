"""Live streaming session: transport-agnostic core of the ``/v1/stream`` WebSocket.

Per pushed chunk (any size, any rate, s16le / f32le / μ-law / A-law):

    decode ─► resample → enhancer native rate ─► enhancer.stream() ─► resample → client rate
       │                                              │                        (audio back)
       └► resample 16 kHz ─► metrics/mel (input)      └► resample 16 kHz ─► VAD ─► metrics/mel

Every resampler/enhancer/VAD is a *stateful stream*, so chunk boundaries never create
clicks or discontinuities, and output is identical to offline processing (see tests).
Resampling uses a ~1 ms integer-ratio FIR (:mod:`audio_telemetry.core.resample`) rather
than soxr HQ, whose streaming mode would add 21–137 ms per hop.
Telemetry is emitted every ``telemetry_interval_ms`` of *audio* time, so it is
deterministic regardless of network jitter.
"""

from __future__ import annotations

import time
import uuid
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from audio_telemetry.config import get_settings
from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.core.resample import StreamResampler
from audio_telemetry.processors import diagnostics as dx
from audio_telemetry.processors import g711
from audio_telemetry.processors.dnsmos import get_default_scorer
from audio_telemetry.processors.enhancer import ENHANCERS, blend, get_enhancer
from audio_telemetry.processors.spectral import MelStream, encode_mel
from audio_telemetry.processors.vad import (
    OnlineSegmenter,
    SileroVADStream,
    VADParams,
    probabilities_to_segments,
)
from audio_telemetry.schemas import StreamConfig

WORK_SR = 16_000
FRAME = 160  # 10 ms metric frames @ 16 kHz
WINDOW_FRAMES = 300  # 3 s rolling window for noise floor / SNR
VAD_HOP_S = 512 / WORK_SR


class StreamError(ValueError):
    pass


# ---------------------------------------------------------------------------- codecs


def decode_payload(data: bytes, encoding: str) -> np.ndarray:
    if encoding == "pcm_s16le":
        return np.frombuffer(data[: len(data) // 2 * 2], "<i2").astype(np.float32) / 32768.0
    if encoding == "pcm_f32le":
        return np.frombuffer(data[: len(data) // 4 * 4], "<f4").astype(np.float32)
    if encoding == "pcm_mulaw":
        return g711.mulaw_decode(data)
    if encoding == "pcm_alaw":
        return g711.alaw_decode(data)
    raise StreamError(f"unsupported encoding {encoding}")


def encode_payload(x: np.ndarray, encoding: str) -> bytes:
    x = np.clip(x, -1.0, 1.0)
    if encoding == "pcm_s16le":
        return np.round(x * 32767).astype("<i2").tobytes()
    if encoding == "pcm_f32le":
        return x.astype("<f4").tobytes()
    if encoding == "pcm_mulaw":
        return g711.mulaw_encode(x).tobytes()
    return g711.alaw_encode(x).tobytes()


class _LevelMeter:
    """10 ms frame powers over a rolling 3 s window → level, noise floor, blind SNR."""

    def __init__(self) -> None:
        self._pending = np.zeros(0, np.float32)
        self.powers: deque[float] = deque(maxlen=WINDOW_FRAMES)
        self._interval: list[float] = []

    def push(self, x16: np.ndarray) -> None:
        buf = np.concatenate([self._pending, x16])
        n = buf.size // FRAME
        if n:
            p = np.mean(buf[: n * FRAME].reshape(n, FRAME).astype(np.float64) ** 2, axis=1)
            self.powers.extend(p.tolist())
            self._interval.extend(p.tolist())
        self._pending = buf[n * FRAME :]

    def snapshot(self) -> dict:
        interval = np.asarray(self._interval) if self._interval else np.zeros(1)
        self._interval = []
        window = np.asarray(self.powers) if self.powers else np.zeros(1)
        noise_db, snr = dx.estimate_noise_and_snr(window)
        return {
            "rms_dbfs": round(float(10 * np.log10(max(interval.mean(), 1e-12))), 2),
            "noise_floor_dbfs": round(noise_db, 2),
            "snr_db": None if snr is None else round(snr, 2),
        }


@dataclass
class _Timers:
    ms: dict[str, float] = field(default_factory=dict)

    def add(self, key: str, t0: float) -> float:
        now = time.perf_counter()
        self.ms[key] = self.ms.get(key, 0.0) + (now - t0) * 1000
        return now

    def pop(self) -> dict[str, float]:
        out = {k: round(v, 3) for k, v in self.ms.items()}
        self.ms = {}
        return out


Event = tuple[str, object]  # ("json", dict) | ("audio", bytes)


class StreamSession:
    def __init__(self, cfg: StreamConfig, *, retain_history: bool = True) -> None:
        self.cfg = cfg
        self.id = uuid.uuid4().hex[:12]
        self.in_sr = cfg.sample_rate
        self._to16_in = StreamResampler(self.in_sr, WORK_SR)
        self._meter_in, self._meter_out = _LevelMeter(), _LevelMeter()
        self._mel_in = MelStream(WORK_SR, cfg.n_mels) if cfg.mel else None
        self._mel_out = MelStream(WORK_SR, cfg.n_mels) if cfg.mel else None
        self._mel_buf: dict[str, list[np.ndarray]] = {"in": [], "out": []}
        self._vad_params = VADParams(threshold=cfg.vad_threshold)
        self._vad: SileroVADStream | None = None
        self._segmenter: OnlineSegmenter | None = None
        self._retain_history = retain_history
        self._speech_frames = self._vad_frames = 0
        self._probs: list[float] = []
        self._interval_probs: list[float] = []
        self._timers = _Timers()
        self._in_samples = 0
        self._buffered_samples = 0
        self._since_telemetry = 0
        self._interval_proc_ms = 0.0
        self._total_proc_ms = 0.0
        self.clipped_samples = 0  # cumulative, including a final partial telemetry window
        self._clipped = 0
        self._peak = 0.0
        self._rec_in: list[np.ndarray] = []
        self._rec_out: list[np.ndarray] = []
        self._rec_frames = self._rec_output_frames = 0
        self._rec_truncated = False
        self.switches: list[dict] = []
        self._enhancer_name = "none"
        self._mix = cfg.enhancer_mix
        self._set_enhancer(cfg.enhancer)
        self._set_vad(cfg.vad)

    # ------------------------------------------------------------------ configuration

    def _set_enhancer(self, name: str) -> None:
        if name == "auto":
            raise StreamError("enhancer='auto' (ASR-aware routing) is batch-only for now")
        if name != "none":
            cls = ENHANCERS.get(name)
            if cls is None:
                raise StreamError(f"unknown enhancer {name!r}")
            if not cls.can_stream():
                streaming = [n for n, c in ENHANCERS.items() if c.can_stream()]
                hint = (
                    " (needs models/enhancers/dfn3_stream.onnx)" if name == "deepfilternet3" else ""
                )
                raise StreamError(
                    f"{name} is offline-only here{hint}; streaming backends: {streaming}"
                )
        if name == "none":
            self._enh = None
            self._enh_sr = self.in_sr
        else:
            enh = get_enhancer(name)
            self._enh, self._enh_sr = enh.stream(), enh.sample_rate
        self._enhancer_name = name
        # Dry/wet: raw audio at the enhancer rate, delayed by the stream's own lag so the
        # two stay sample-aligned. Kept even at mix=1 so the mix can change live.
        delay = cls.stream_delay_samples if name != "none" else 0
        self._dry = np.zeros(delay, np.float32)
        self._to_enh = StreamResampler(self.in_sr, self._enh_sr)
        self._enh_to16 = StreamResampler(self._enh_sr, WORK_SR)
        self._enh_to_client = StreamResampler(self._enh_sr, self.in_sr)

    def _set_vad(self, enabled: bool) -> None:
        if enabled and self._vad is None:
            self._vad = SileroVADStream(WORK_SR)
            self._segmenter = OnlineSegmenter(self._vad.hop_s, self._vad_params)
            # keep the VAD timeline aligned with stream time if enabled mid-session
            self._segmenter.index = self._vad_frames
        elif not enabled:
            self._vad, self._segmenter = None, None

    def _wet_dry(self, xe: np.ndarray | None, ye: np.ndarray) -> np.ndarray:
        """Blend enhancer output with the delay-matched raw input (``xe`` None = flush)."""
        if xe is not None:
            self._dry = np.concatenate([self._dry, xe])
        else:  # flush: the enhancer pads its tail with zeros past the real input
            self._dry = np.concatenate([self._dry, np.zeros(max(0, ye.size - self._dry.size),
                                                            np.float32)])  # fmt: skip
        dry, self._dry = self._dry[: ye.size], self._dry[ye.size :]
        return blend(ye, dry, self._mix)

    def reconfigure(
        self, enhancer: str | None = None, vad: bool | None = None, mix: float | None = None
    ) -> list[Event]:
        """Live switch. The outgoing enhancer's buffered tail is flushed first, so no
        audio is dropped (the new backend then adds its own algorithmic latency)."""
        t = round(self._in_samples / self.in_sr, 3)
        events: list[Event] = []
        changed = False
        if mix is not None and not 0.0 < mix <= 1.0:
            raise StreamError("enhancer_mix must be in (0, 1]")
        if enhancer is not None and enhancer != self._enhancer_name:
            old_enh, old_to_client, old_dry = self._enh, self._enh_to_client, self._dry
            self._set_enhancer(enhancer)  # raises before touching state if invalid
            if old_enh is not None:
                new_dry, self._dry = self._dry, old_dry
                tail = old_to_client(self._wet_dry(None, old_enh.flush()), last=True)
                self._dry = new_dry
                if tail.size:
                    self._record(np.zeros(0, np.float32), tail)
                    if self.cfg.return_audio:
                        events.append(("audio", encode_payload(tail, self.cfg.encoding)))
            # Flushing the old stream may emit padded audio. The new stream starts empty.
            self._buffered_samples = 0
            changed = True
        if mix is not None and float(mix) != self._mix:
            self._mix, changed = float(mix), True
        # Passive, unrecorded uploads never build a summary and may run indefinitely.
        if changed and self._retain_history and not self._rec_truncated:
            self.switches.append({"t_s": t, "enhancer": self._enhancer_name,
                                  "enhancer_mix": self._mix})  # fmt: skip
        if vad is not None:
            self._set_vad(vad)
        events.append(("json", {"type": "config_ack", "t_s": t, **self.describe()}))
        return events

    def describe(self) -> dict:
        cls = ENHANCERS.get(self._enhancer_name)
        resample_ms = self._to_enh.delay_ms + self._enh_to_client.delay_ms
        return {
            "session_id": self.id,
            "enhancer": self._enhancer_name,
            "enhancer_sample_rate": self._enh_sr,
            "enhancer_mix": self._mix,
            "algorithmic_latency_ms": round(
                (cls.algorithmic_latency_ms if cls else 0.0) + resample_ms, 2
            ),  # fmt: skip
            "resampler_latency_ms": round(resample_ms, 2),
            "vad": self._vad is not None,
            "sample_rate": self.in_sr,
            "encoding": self.cfg.encoding,
        }

    # ------------------------------------------------------------------------ hot path

    def push(self, data: bytes) -> list[Event]:
        t_start = t = time.perf_counter()
        x = decode_payload(data, self.cfg.encoding)
        if x.size == 0:
            return []
        t = self._timers.add("decode", t)
        self._in_samples += x.size
        self._since_telemetry += x.size
        self._peak = max(self._peak, float(np.max(np.abs(x))))
        clipped = int(np.count_nonzero(np.abs(x) >= 0.999))
        self._clipped += clipped
        self.clipped_samples += clipped

        x16 = self._to16_in(x)
        t = self._timers.add("resample", t)

        if self._enh is not None:
            xe = self._to_enh(x)
            ye = self._wet_dry(xe, self._enh.process(xe))
            t = self._timers.add("enhance", t)
            y16 = self._enh_to16(ye)
            y_client = self._enh_to_client(ye)
            t = self._timers.add("resample", t)
        else:
            y16, y_client = x16, x

        events: list[Event] = []
        if self._vad is not None:
            probs = self._vad.push(y16)
            self._vad_frames += probs.size
            self._speech_frames += int(
                np.count_nonzero(probs.astype(float) >= self._vad_params.threshold)
            )
            if self._retain_history and not self._rec_truncated:
                self._probs.extend(probs.tolist())
            self._interval_probs.extend(probs.tolist())
            events.extend(("json", e) for e in self._segmenter.push(probs))
            t = self._timers.add("vad", t)

        self._meter_in.push(x16)
        self._meter_out.push(y16)
        if self._mel_in is not None:
            self._mel_buf["in"].append(self._mel_in.push(x16))
            self._mel_buf["out"].append(self._mel_out.push(y16))
        t = self._timers.add("metrics", t)

        self._record(x, y_client)
        self._buffered_samples += x.size - y_client.size
        if self.cfg.return_audio and y_client.size:
            events.append(("audio", encode_payload(y_client, self.cfg.encoding)))

        proc_ms = (time.perf_counter() - t_start) * 1000
        self._interval_proc_ms += proc_ms
        self._total_proc_ms += proc_ms
        if self._since_telemetry >= self.cfg.telemetry_interval_ms * self.in_sr / 1000:
            events.append(("json", self._telemetry()))
        return events

    def _record(self, x: np.ndarray, y: np.ndarray) -> None:
        if not self.cfg.record or self._rec_truncated:
            return
        # Both sides have independent lengths while the enhancer buffers and flushes.
        limit = max(0, get_settings().max_stream_record_s * self.in_sr)
        if self._rec_frames + x.size > limit:
            self._rec_truncated = True
            x = x[: limit - self._rec_frames]
        y = y[: limit - self._rec_output_frames]
        if x.size or y.size:
            self._rec_in.append(x.copy())
            self._rec_out.append(np.asarray(y, np.float32).copy())
            self._rec_frames += x.size
            self._rec_output_frames += y.size

    def _telemetry(self) -> dict:
        audio_ms = self._since_telemetry / self.in_sr * 1000
        stages = self._timers.pop()
        msg: dict = {
            "type": "telemetry",
            "t_s": round(self._in_samples / self.in_sr, 3),
            "input": {**self._meter_in.snapshot(), "peak_dbfs": round(
                float(20 * np.log10(max(self._peak, 1e-9))), 2), "clipped_samples": self._clipped},
            "output": self._meter_out.snapshot(),
            "latency": {
                "algorithmic_ms": self.describe()["algorithmic_latency_ms"],
                "buffered_ms": round(self._buffered_samples / self.in_sr * 1000, 1),
                "stages_ms": stages,
                "processing_ms": round(self._interval_proc_ms, 3),
                "rtf": round(self._interval_proc_ms / max(audio_ms, 1e-9), 4),
            },
        }  # fmt: skip
        if self._vad is not None:
            ip = self._interval_probs
            msg["vad"] = {
                "prob": round(ip[-1], 3) if ip else None,
                "max_prob": round(max(ip), 3) if ip else None,
                "in_speech": self._segmenter.in_speech,
                "speech_ratio": round(self._speech_frames / self._vad_frames, 4)
                if self._vad_frames
                else 0.0,
            }
        if self._mel_in is not None:
            for key in ("in", "out"):
                frames = [f for f in self._mel_buf[key] if f.size]
                if frames:
                    msg[f"mel_{key}"] = encode_mel(np.concatenate(frames), FRAME / WORK_SR)
                self._mel_buf[key] = []
        self._interval_probs = []
        self._since_telemetry = 0
        self._interval_proc_ms = 0.0
        self._clipped = 0
        self._peak = 0.0
        return msg

    # ----------------------------------------------------------------------------- end

    def finish(self) -> SessionResult:
        """Flush buffered tails and build the end-of-session report."""
        tail = np.zeros(0, np.float32)
        if self._enh is not None:
            tail = self._enh_to_client(self._wet_dry(None, self._enh.flush()), last=True)
            if tail.size:
                self._record(np.zeros(0, np.float32), tail)
        duration = self._in_samples / self.in_sr
        summary: dict = {
            "type": "summary",
            **self.describe(),
            "duration_s": round(duration, 3),
            "processing_ms": round(self._total_proc_ms, 2),
            "rtf": round(self._total_proc_ms / 1000 / max(duration, 1e-9), 4),
            "enhancer_switches": self.switches,
            "recording_truncated": self._rec_truncated,
        }
        if self._probs:
            # Do not stretch the last speech event through unrecorded audio.
            covered = self._rec_frames / self.in_sr if self._rec_truncated else duration
            probs = np.asarray(self._probs)
            if self._rec_truncated:
                probs = probs[: int(covered / VAD_HOP_S)]
            segs = probabilities_to_segments(probs, VAD_HOP_S, covered, self._vad_params)
            speech = sum(sg.end_s - sg.start_s for sg in segs)
            summary["vad"] = {
                "segments": [sg.model_dump() for sg in segs],
                "speech_s": round(speech, 3),
                "speech_ratio": round(speech / max(covered, 1e-9), 4),
            }
        rec_in = rec_out = None
        if self._rec_in:
            rec_in = AudioSignal(np.concatenate(self._rec_in), self.in_sr)
            rec_out = AudioSignal(np.concatenate(self._rec_out), self.in_sr)
            scorer = get_default_scorer() if self.cfg.dnsmos else None
            pre = dx.analyze(rec_in.standardize(WORK_SR), scorer)
            summary["quality_pre"] = pre.model_dump(mode="json")
            if self._enhancer_name != "none" or self.switches:
                post = dx.analyze(rec_out.standardize(WORK_SR), scorer)
                summary["quality_post"] = post.model_dump(mode="json")
                summary["quality_delta"] = dx.compare(pre, post).model_dump(mode="json")
            if self.switches:
                summary["note"] = "Enhancer switched mid-session; post metrics mix backends."
        tail_bytes = encode_payload(tail, self.cfg.encoding) if tail.size else b""
        return SessionResult(summary, rec_in, rec_out, tail_bytes if self.cfg.return_audio else b"")


@dataclass
class SessionResult:
    summary: dict
    recorded_input: AudioSignal | None
    recorded_output: AudioSignal | None  # what the listener heard (client rate)
    tail_audio: bytes  # flushed enhancer tail, to send before the summary
