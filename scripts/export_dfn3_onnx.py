"""Export DeepFilterNet3 as a one-frame-at-a-time ONNX model for live streams.

    pip install '.[dfn]'                 # PyTorch + deepfilternet, needed only for this export
    python scripts/export_dfn3_onnx.py   # → models/enhancers/dfn3_stream.onnx (+ .json)

The stock model runs a whole spectrogram at once. Its only cross-frame parts are three
causal convolutions over time (kernels 3, 3 and 5 frames) and three GRUs, so a step graph
that takes one new 10 ms frame plus those buffers / hidden states, and hands them back
updated, gives the same output frame by frame. Features, STFT, the ERB mask and the deep
filter stay in numpy (``audio_telemetry.processors.dfn3_stream``); the graph only maps
features to an ERB gain mask, deep-filter coefficients and a local-SNR estimate.

Checks itself: the step graph, run frame by frame in onnxruntime, must match the stock
PyTorch model on 5 s of noise to float precision.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "enhancers" / "dfn3_stream.onnx"


def load_model():  # noqa: ANN201
    sys.path.insert(0, str(ROOT / "src"))
    from audio_telemetry.processors.enhancer import DeepFilterNet3Enhancer

    enh = DeepFilterNet3Enhancer()
    return enh._model.eval(), enh._state


def run_seq(seq: nn.Sequential, x: Tensor) -> Tensor:
    """A causal conv block minus its time padding (the caller passes the past frames)."""
    for layer in seq:
        if not isinstance(layer, nn.ConstantPad2d):
            x = layer(x)
    return x


class Step(nn.Module):
    """One DeepFilterNet3 frame. Shapes are for batch 1.

    In: ``feat_erb`` [1,1,1,32], ``feat_spec`` [1,2,1,96] (newest frame) and the state.
    Out: ``mask`` [32], ``coefs`` [5,96,2] (deep-filter taps for frames t-2…t+2),
    ``lsnr`` [1], then the new state. The output belongs to the frame two hops *before*
    the newest one (the model's 2-frame look-ahead).
    """

    def __init__(self, m: nn.Module) -> None:
        super().__init__()
        self.m = m

    def forward(self, feat_erb, feat_spec, erb_buf, spec_buf, c0_buf, h_enc, h_erb, h_df):  # noqa: ANN001, ANN201
        enc, dec, dfd = self.m.enc, self.m.erb_dec, self.m.df_dec
        erb_in = torch.cat([erb_buf, feat_erb], 2)  # [1,1,3,32]
        spec_in = torch.cat([spec_buf, feat_spec], 2)  # [1,2,3,96]
        e0 = run_seq(enc.erb_conv0, erb_in)
        e1 = enc.erb_conv1(e0)
        e2 = enc.erb_conv2(e1)
        e3 = enc.erb_conv3(e2)
        c0 = run_seq(enc.df_conv0, spec_in)  # [1,64,1,96]
        c1 = enc.df_conv1(c0)
        cemb = enc.df_fc_emb(c1.permute(0, 2, 3, 1).flatten(2))
        emb = enc.combine(e3.permute(0, 2, 3, 1).flatten(2), cemb)
        emb, h_enc = enc.emb_gru(emb, h_enc)
        lsnr = enc.lsnr_fc(emb) * enc.lsnr_scale + enc.lsnr_offset

        x, h_erb = dec.emb_gru(emb, h_erb)
        f8 = e3.shape[3]
        x = x.view(1, 1, f8, -1).permute(0, 3, 1, 2)
        x = dec.convt3(dec.conv3p(e3) + x)
        x = dec.convt2(dec.conv2p(e2) + x)
        x = dec.convt1(dec.conv1p(e1) + x)
        mask = dec.conv0_out(dec.conv0p(e0) + x)  # [1,1,1,32]

        c, h_df = dfd.df_gru(emb, h_df)
        c = c + dfd.df_skip(emb)
        c0_in = torch.cat([c0_buf, c0], 2)  # [1,64,5,96]
        cp = run_seq(dfd.df_convp, c0_in).permute(0, 2, 3, 1)  # [1,1,96,10]
        coefs = dfd.df_out(c).view(1, 1, dfd.df_bins, dfd.df_out_ch) + cp
        coefs = coefs.view(dfd.df_bins, dfd.df_order, 2).permute(1, 0, 2)  # [5,96,2]
        return (mask.reshape(-1), coefs, lsnr.reshape(-1), erb_in[:, :, 1:], spec_in[:, :, 1:],
                c0_in[:, :, 1:], h_enc, h_erb, h_df)  # fmt: skip


def zero_state() -> dict[str, np.ndarray]:
    z = lambda *s: np.zeros(s, np.float32)  # noqa: E731
    return {"erb_buf": z(1, 1, 2, 32), "spec_buf": z(1, 2, 2, 96), "c0_buf": z(1, 64, 4, 96),
            "h_enc": z(1, 1, 256), "h_erb": z(2, 1, 256), "h_df": z(2, 1, 256)}  # fmt: skip


IN = ("feat_erb", "feat_spec", *zero_state())
OUT_NAMES = ("mask", "coefs", "lsnr", *(f"new_{k}" for k in zero_state()))


def main() -> None:
    model, state = load_model()
    step = Step(model).eval()
    st = zero_state()
    args = (torch.zeros(1, 1, 1, 32), torch.zeros(1, 2, 1, 96), *map(torch.from_numpy, st.values()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(step, args, str(OUT), input_names=list(IN),
                          output_names=list(OUT_NAMES), opset_version=17, dynamo=False)  # fmt: skip
    meta = {
        "sr": 48000, "fft_size": 960, "hop_size": 480, "nb_erb": 32, "nb_df": 96,
        "df_order": 5, "lookahead": 2, "erb_widths": [int(w) for w in state.erb_widths()],
        "source": "DeepFilterNet3 (Schröter et al., 2023), checkpoint model_120.ckpt.best",
    }  # fmt: skip
    OUT.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
    check(model, state)


def check(model: nn.Module, state) -> None:  # noqa: ANN001
    """Frame-by-frame ONNX vs the stock model's mask / coefficients on the same features."""
    import onnxruntime as ort
    from df.enhance import df_features

    rng = np.random.default_rng(0)
    audio = torch.from_numpy(rng.standard_normal((1, 48000 * 5)).astype(np.float32) * 0.05)
    spec, feat_erb, feat_spec = df_features(audio, state, 96)
    with torch.inference_mode():
        _, m_ref, lsnr_ref, coefs_ref = model(spec, feat_erb, feat_spec)
    m_ref = m_ref[0, 0].numpy()  # [T,32]
    coefs_ref = coefs_ref[0, :, :, :, :].permute(1, 0, 2, 3).numpy()  # [T,5,96,2]
    sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    st = zero_state()
    fe = feat_erb.numpy()
    fs = feat_spec[:, 0].permute(0, 3, 1, 2).numpy()  # [1,2,T,96]
    n = fe.shape[2]
    masks, coefs = [], []
    for i in range(2, n):  # model time t = i - 2 sees features of frame i
        out = sess.run(None, {"feat_erb": fe[:, :, i : i + 1], "feat_spec": fs[:, :, i : i + 1],
                              **st})  # fmt: skip
        masks.append(out[0])
        coefs.append(out[1])
        st = dict(zip(st, out[3:], strict=True))
    t = len(masks)
    dm = np.abs(np.array(masks) - m_ref[:t]).max()
    dc = np.abs(np.array(coefs) - coefs_ref[:t]).max()
    print(f"max |Δ| vs PyTorch over {t} frames: mask {dm:.2e}, coefs {dc:.2e}")
    assert dm < 1e-4 and dc < 1e-4, "streaming graph disagrees with the stock model"


if __name__ == "__main__":
    main()
