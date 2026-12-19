"""DeepFilterNet3 for live streams: numpy signal path around a one-frame ONNX step graph.

The graph (``models/enhancers/dfn3_stream.onnx``, made by ``scripts/export_dfn3_onnx.py``
from the stock checkpoint) maps one frame of features to an ERB gain mask and deep-filter
taps. Everything else is here and mirrors libDF, DeepFilterNet's Rust signal code:

* STFT: 960-point Vorbis window, 480 hop (10 ms at 48 kHz), scaled so analysis →
  synthesis is the identity.
* Features: ERB band power in dB and the first 96 bins, each normalised by an exponential
  running mean (α = 0.99, about 1 s), exactly as in training.
* Output for frame *t* needs features up to *t* + 2 (the model's look-ahead), so a frame
  leaves 2 hops after it arrives. With the STFT's own half-frame that is 1440 samples
  (30 ms) from input to output.

No PyTorch at run time. ``tests/test_enhancer.py`` checks it against the PyTorch model.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import numpy as np

ALPHA = 0.99  # libDF get_norm_alpha(): exp(-hop / sr / τ) with τ = 1 s, rounded
DELAY_SAMPLES = 1440  # 480 (STFT overlap) + 2 × 480 (look-ahead)


def vorbis_window(n: int) -> np.ndarray:
    h = n // 2
    s = np.sin(0.5 * np.pi * (np.arange(n) + 0.5) / h)
    return np.sin(0.5 * np.pi * s * s)


@cache
def load(path: Path):  # noqa: ANN201
    import onnxruntime as ort

    meta = json.loads(path.with_suffix(".json").read_text())
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1  # one 10 ms frame at a time: latency-bound, not FLOP-bound
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    return sess, meta


class DFN3Stream:
    """Stateful 48 kHz chunk processor. ``process`` output lags input by DELAY_SAMPLES."""

    def __init__(self, sess, meta: dict) -> None:  # noqa: ANN001
        self.sess = sess
        self.n_fft, self.hop = meta["fft_size"], meta["hop_size"]
        self.nb_df, self.order = meta["nb_df"], meta["df_order"]
        self.look = meta["lookahead"]
        widths = np.asarray(meta["erb_widths"])
        self.band = np.repeat(np.arange(widths.size), widths)  # bin → ERB band
        self.widths = widths.astype(np.float32)
        self.window = vorbis_window(self.n_fft).astype(np.float32)
        self.wnorm = 2.0 * self.hop / self.n_fft**2
        self.in_mem = np.zeros(self.n_fft - self.hop, np.float32)
        self.out_mem = np.zeros(self.n_fft - self.hop, np.float32)
        self.erb_state = np.linspace(-60, -90, widths.size).astype(np.float32)
        self.unit_state = np.linspace(0.001, 0.0001, self.nb_df).astype(np.float32)
        n_bins = self.n_fft // 2 + 1
        self.specs = np.zeros((self.order, n_bins), np.complex64)  # frames t-2 … t+2
        self.frames = 0
        self.state = {
            "erb_buf": np.zeros((1, 1, 2, widths.size), np.float32),
            "spec_buf": np.zeros((1, 2, 2, self.nb_df), np.float32),
            "c0_buf": np.zeros((1, 64, 4, self.nb_df), np.float32),
            "h_enc": np.zeros((1, 1, 256), np.float32),
            "h_erb": np.zeros((2, 1, 256), np.float32),
            "h_df": np.zeros((2, 1, 256), np.float32),
        }
        self.pending = np.zeros(0, np.float32)
        self.lsnr: list[float] = []  # model's local SNR estimate per frame, dB

    def _features(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.bincount(self.band, (x.real**2 + x.imag**2), self.widths.size) / self.widths
        erb = 10 * np.log10(p + 1e-10).astype(np.float32)
        self.erb_state = erb * (1 - ALPHA) + self.erb_state * ALPHA
        feat_erb = (erb - self.erb_state) / 40.0
        low = x[: self.nb_df]
        self.unit_state = np.abs(low) * (1 - ALPHA) + self.unit_state * ALPHA
        low = low / np.sqrt(self.unit_state)
        feat_spec = np.stack([low.real, low.imag]).astype(np.float32)
        return feat_erb[None, None, None, :], feat_spec[None, :, None, :]

    def _frame(self, hop: np.ndarray) -> np.ndarray:
        buf = np.concatenate([self.in_mem, hop])
        self.in_mem = buf[self.hop :]
        x = (np.fft.rfft(buf * self.window) * self.wnorm).astype(np.complex64)
        fe, fs = self._features(x)
        self.specs = np.roll(self.specs, -1, axis=0)
        self.specs[-1] = x
        self.frames += 1
        if self.frames <= self.look:  # the model starts once it can see 2 frames ahead
            return np.zeros(self.hop, np.float32)
        out = self.sess.run(None, {"feat_erb": fe, "feat_spec": fs, **self.state})
        mask, coefs, lsnr = out[0], out[1], out[2]
        self.state = dict(zip(self.state, out[3:], strict=True))
        self.lsnr.append(float(lsnr[0]))
        spec = self.specs[self.order - 1 - self.look]  # frame t (2 hops back)
        y = spec * mask[self.band]
        taps = coefs[..., 0] + 1j * coefs[..., 1]  # [order, nb_df]
        y[: self.nb_df] = np.sum(taps * self.specs[:, : self.nb_df], axis=0)
        t = np.fft.irfft(y, n=self.n_fft).astype(np.float32) * (self.n_fft * self.window)
        ready = t[: self.hop] + self.out_mem
        self.out_mem = t[self.hop :]
        return ready

    def process(self, chunk: np.ndarray) -> np.ndarray:
        self.pending = np.concatenate([self.pending, chunk.astype(np.float32, copy=False)])
        n = self.pending.size // self.hop
        outs = [self._frame(self.pending[i * self.hop : (i + 1) * self.hop]) for i in range(n)]
        self.pending = self.pending[n * self.hop :]
        return np.concatenate(outs) if outs else np.zeros(0, np.float32)

    def flush(self) -> np.ndarray:
        pad = (-self.pending.size) % self.hop + DELAY_SAMPLES
        return self.process(np.zeros(pad, np.float32))
