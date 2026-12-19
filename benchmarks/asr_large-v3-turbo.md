# ASR-in-the-loop benchmark — Whisper `large-v3-turbo`

60 LibriSpeech test-clean utterances × 14 conditions × 4 front-ends (3360 decodes). Corpus WER (%) with utterance-bootstrap 95 % CI; Δ = paired change vs. raw audio (pp). **Bold Δ** = the 95 % CI excludes zero. Noise: MS-SNSD test clips; `tel` = 8 kHz G.711 μ-law channel.

| Condition | raw | GTCRN | RNNoise | DFN3 |
|---|---|---|---|---|
| `clean|wb` | 1.6 (0.9–2.5) | 1.6 (Δ -0.1) | 1.8 (Δ +0.1) | 1.6 (Δ +0.0) |
| `aircon@10|wb` | 2.0 (1.2–2.8) | 3.2 (Δ **+1.2**) | 2.6 (Δ **+0.6**) | 2.7 (Δ **+0.8**) |
| `aircon@5|wb` | 3.0 (1.9–4.2) | 4.1 (Δ **+1.2**) | 6.2 (Δ **+3.3**) | 6.3 (Δ **+3.4**) |
| `babble@10|wb` | 3.2 (2.1–4.4) | 4.3 (Δ **+1.2**) | 7.7 (Δ **+4.5**) | 5.1 (Δ **+1.9**) |
| `babble@5|wb` | 5.8 (4.0–7.9) | 10.2 (Δ **+4.3**) | 24.7 (Δ **+18.9**) | 16.6 (Δ **+10.7**) |
| `typing@10|wb` | 1.6 (0.8–2.4) | 2.5 (Δ **+1.0**) | 2.2 (Δ **+0.6**) | 2.8 (Δ **+1.2**) |
| `typing@5|wb` | 2.1 (1.3–2.9) | 3.0 (Δ **+0.9**) | 3.0 (Δ **+1.0**) | 2.8 (Δ **+0.8**) |
| `vacuum@10|wb` | 2.6 (1.6–3.7) | 3.4 (Δ **+0.8**) | 4.9 (Δ **+2.3**) | 3.2 (Δ +0.5) |
| `vacuum@5|wb` | 3.3 (2.1–4.6) | 5.4 (Δ **+2.1**) | 9.1 (Δ **+5.8**) | 5.6 (Δ **+2.3**) |
| `clean|tel` | 1.4 (0.7–2.3) | 1.9 (Δ +0.5) | 2.1 (Δ **+0.6**) | 2.7 (Δ **+1.2**) |
| `aircon@10|tel` | 3.2 (1.9–4.5) | 6.9 (Δ **+3.8**) | 4.5 (Δ **+1.3**) | 7.3 (Δ **+4.2**) |
| `babble@10|tel` | 4.1 (2.6–5.9) | 7.7 (Δ **+3.6**) | 9.8 (Δ **+5.7**) | 16.3 (Δ **+12.2**) |
| `typing@10|tel` | 1.9 (1.2–2.8) | 3.8 (Δ **+1.9**) | 3.0 (Δ **+1.1**) | 4.7 (Δ **+2.8**) |
| `vacuum@10|tel` | 2.7 (1.7–3.8) | 5.6 (Δ **+2.9**) | 5.8 (Δ **+3.1**) | 7.1 (Δ **+4.5**) |

## Pooled over all noisy conditions

- **raw**: WER 2.95%
- **GTCRN**: WER 5.00%, Δ +2.05 pp (95 % CI +1.76 … +2.39); significantly better in 0/12 conditions
- **RNNoise**: WER 6.96%, Δ +4.01 pp (95 % CI +3.42 … +4.69); significantly better in 0/12 conditions
- **DFN3**: WER 6.72%, Δ +3.77 pp (95 % CI +3.19 … +4.42); significantly better in 0/12 conditions

## Does a better DNSMOS mean better ASR?

Spearman ρ between ΔDNSMOS-OVRL and ΔWER per (utterance, condition, enhancer): **+0.14** (p = 2e-12, n = 2520). When an enhancer raised OVRL by > 0.3, WER still got *worse* in **37%** of cases.
