"""Non-intrusive speech quality (Microsoft DNSMOS P.835) via ONNX Runtime.

Model: ``sig_bak_ovr.onnx`` from microsoft/DNS-Challenge (raw 16 kHz waveform in, 9.01 s
windows; the reference hops 1 s, we default to 4.5 s for latency). Raw outputs are mapped
to MOS with the official polynomial calibration.
Download with ``python scripts/download_models.py``.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from audio_telemetry.config import get_settings
from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.schemas import DNSMOSScores

SR = 16_000
INPUT_LENGTH_S = 9.01

# Calibration polynomials from DNSMOS/dnsmos_local.py (non-personalised model).
_P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
_P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
_P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])


class DNSMOSScorer:
    def __init__(
        self,
        model_path: Path,
        *,
        max_windows: int = 20,
        hop_s: float = 4.5,
        threads: int = 4,
    ) -> None:
        self.model_path = Path(model_path)
        self.max_windows = max_windows
        self.hop_s = hop_s
        self.threads = threads
        self._session = None
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls) -> DNSMOSScorer | None:
        s = get_settings()
        path = s.models_dir / "dnsmos" / "sig_bak_ovr.onnx"
        if not (s.dnsmos_enabled and path.exists()):
            return None
        return cls(
            path, max_windows=s.dnsmos_max_windows, hop_s=s.dnsmos_hop_s, threads=s.onnx_threads
        )

    def _sess(self):  # noqa: ANN202
        if self._session is None:
            with self._lock:
                if self._session is None:
                    import onnxruntime as ort

                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = self.threads
                    opts.inter_op_num_threads = 1
                    self._session = ort.InferenceSession(
                        str(self.model_path), opts, providers=["CPUExecutionProvider"]
                    )
                    self._input = self._session.get_inputs()[0].name
        return self._session

    def warmup(self) -> None:
        """Create the session and run one window so the first real request isn't slower."""
        if self._session is None:
            self._sess().run(None, {self._input: np.zeros((1, int(INPUT_LENGTH_S * SR)),
                                                          np.float32)})  # fmt: skip

    def score(self, signal: AudioSignal) -> DNSMOSScores:
        audio = signal.standardize(SR).samples.astype(np.float32)
        win = int(INPUT_LENGTH_S * SR)
        if audio.size == 0:
            raise ValueError("Cannot score empty audio")
        while audio.size < win:  # reference implementation tiles short clips
            audio = np.concatenate([audio, audio])

        hop = max(int(self.hop_s * SR), 1)
        starts = np.arange(0, audio.size - win + 1, hop)
        if starts.size > self.max_windows:  # spread a bounded number of windows evenly
            starts = starts[np.linspace(0, starts.size - 1, self.max_windows).astype(int)]
        batch = np.stack([audio[s : s + win] for s in starts if s + win <= audio.size])

        raw = self._sess().run(None, {self._input: batch})[0]  # (N, 3) → sig, bak, ovr
        sig, bak, ovr = _P_SIG(raw[:, 0]), _P_BAK(raw[:, 1]), _P_OVR(raw[:, 2])
        return DNSMOSScores(
            sig=round(float(np.mean(sig)), 3),
            bak=round(float(np.mean(bak)), 3),
            ovrl=round(float(np.mean(ovr)), 3),
            windows=int(batch.shape[0]),
        )


_default: DNSMOSScorer | None = None
_default_loaded = False
_default_lock = threading.Lock()


def get_default_scorer() -> DNSMOSScorer | None:
    """Process-wide scorer (one ONNX session), or None if disabled / model missing."""
    global _default, _default_loaded
    with _default_lock:
        if not _default_loaded:
            _default, _default_loaded = DNSMOSScorer.from_settings(), True
    return _default
