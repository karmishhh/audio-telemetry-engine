# Third-party models and licences

The code in this repository is Apache-2.0 (see [LICENSE](LICENSE)). The pretrained models it
downloads or converts are **not** part of the repository and keep their own licences:

| Model | Used for | Source | Licence |
|---|---|---|---|
| DNSMOS P.835 + P.808 | blind quality scores (SIG / BAK / OVRL) | [microsoft/DNS-Challenge](https://github.com/microsoft/DNS-Challenge) | CC-BY-4.0 |
| Silero VAD | voice activity detection | [snakers4/silero-vad](https://github.com/snakers4/silero-vad) | MIT |
| GTCRN | speech enhancement (16 kHz, streaming) | [Xiaobin-Rong/gtcrn](https://github.com/Xiaobin-Rong/gtcrn) | MIT |
| RNNoise (via `pyrnnoise`) | speech enhancement (48 kHz, streaming) | [xiph/rnnoise](https://github.com/xiph/rnnoise) | BSD-3-Clause |
| DeepFilterNet3 | speech enhancement (48 kHz); converted to ONNX locally by `scripts/export_dfn3_onnx.py` | [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) | MIT or Apache-2.0 |
| pyannote segmentation 3.0 (sherpa-onnx export) | speaker segmentation | [pyannote/pyannote-audio](https://github.com/pyannote/pyannote-audio), [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | MIT |
| NVIDIA NeMo TitaNet-small (sherpa-onnx export) | speaker embeddings | [NVIDIA NeMo](https://github.com/NVIDIA/NeMo), [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | CC-BY-4.0 |
| NVIDIA Sortformer (optional, `[diar-nemo]`) | diarization on CUDA machines | [NVIDIA NeMo](https://github.com/NVIDIA/NeMo) | see its model card |

Committed files derived from these: `models/gender/titanet_gender_head.json` (a linear probe
trained here on TitaNet embeddings of LibriSpeech) and `models/router/*.json` (router weights
trained here). `models/enhancers/dfn3_stream.json` holds DeepFilterNet3's STFT settings.

## Evaluation data (not redistributed)

`scripts/fetch_eval_data.py` downloads these for the benchmarks; nothing from them is committed
apart from the summary numbers in `benchmarks/`.

| Dataset | Licence |
|---|---|
| [LibriSpeech](https://www.openslr.org/12) | CC-BY-4.0 |
| [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) | CC-BY-4.0 |
| [MS-SNSD](https://github.com/microsoft/MS-SNSD) noise clips | MIT |
