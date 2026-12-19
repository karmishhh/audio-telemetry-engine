Machine: `arm64 / Darwin 24.6.0`, CPU only. Clean speech: 20 s of read English speech; 10 noise conditions. RTF = median of 3 warm runs.

| Backend | Native SR | Alg. latency | RTF (CPU) | SI-SDRi | DNSMOS SIG | BAK | OVRL |
|---|---|---|---|---|---|---|---|
| noisy input | – | – | – | 0.00 | 2.84 | 1.71 | 1.77 |
| gtcrn | 16 kHz | 32 ms | 0.042 | +8.07 | 2.93 | 3.83 | 2.61 |
| rnnoise | 48 kHz | 20 ms | 0.065 | +8.68 | 3.10 | 4.04 | 2.84 |
| deepfilternet3 | 48 kHz | 40 ms | 0.029 | +10.07 | 3.20 | 4.05 | 2.93 |

Per condition (SI-SDRi dB / DNSMOS OVRL):

| Condition | gtcrn | rnnoise | deepfilternet3 |
|---|---|---|---|
| pink 0 dB | +9.0 / 2.40 | +12.1 / 2.56 | +13.9 / 2.76 |
| pink 5 dB | +8.2 / 2.64 | +10.1 / 2.88 | +11.9 / 3.01 |
| pink 10 dB | +6.8 / 2.94 | +7.3 / 3.18 | +9.7 / 3.23 |
| white 0 dB | +12.8 / 2.35 | +12.3 / 2.62 | +14.3 / 2.76 |
| white 5 dB | +11.3 / 2.59 | +10.2 / 3.00 | +12.1 / 2.98 |
| white 10 dB | +9.1 / 2.85 | +7.5 / 3.17 | +9.5 / 3.17 |
| babble 0 dB | +5.5 / 2.33 | +7.5 / 2.57 | +7.9 / 2.58 |
| babble 5 dB | +6.1 / 2.52 | +5.2 / 2.75 | +6.7 / 2.88 |
| babble 10 dB | +6.1 / 2.79 | +4.6 / 2.88 | +4.7 / 3.09 |
| pink 5 dB → G.711 μ-law 8k | +5.8 / 2.67 | +9.9 / 2.85 | +9.9 / 2.88 |
