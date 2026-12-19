# Enhancement router — Whisper `base.en`

1320 (utterance, condition) units, 4 noise types. Corpus WER (%) of each policy; *routed* policies are cross-validated (never scored on the data they were trained on).

| Policy | all units | noisy only | LONO (unseen noise type) |
|---|---|---|---|
| always raw (no enhancement) | 11.79 | 12.58 | 12.58 |
| always gtcrn | 16.20 | 17.37 | 17.37 |
| always rnnoise | 19.55 | 21.09 | 21.09 |
| always deepfilternet3 | 17.73 | 18.92 | 18.92 |
| **router (cheap)** | 11.79 | 12.58 | 12.58 |
| **router (with + dnsmos)** | 11.79 | 12.58 | 12.58 |
| oracle (best per input, unattainable) | 9.86 | 10.54 | 10.54 |

Deployed feature set: **cheap** (DNSMOS features change LONO WER by -0.00 pp). Leaf values = predicted ΔWER for [GTCRN, RNNoise, DFN3]:

```
|--- snr_db <= 5.33
|   |--- noise_variability_db <= 1.21
|   |   |--- value: [0.10, 0.11, 0.07]
|   |--- noise_variability_db >  1.21
|   |   |--- active_ratio <= 0.04
|   |   |   |--- value: [0.08, 0.65, 0.13]
|   |   |--- active_ratio >  0.04
|   |   |   |--- value: [0.10, 0.21, 0.18]
|--- snr_db >  5.33
|   |--- snr_db <= 15.01
|   |   |--- bandwidth_hz <= 3929.70
|   |   |   |--- value: [0.08, 0.06, 0.13]
|   |   |--- bandwidth_hz >  3929.70
|   |   |   |--- value: [0.05, 0.09, 0.05]
|   |--- snr_db >  15.01
|   |   |--- noise_flatness <= 0.00
|   |   |   |--- value: [0.04, 0.01, 0.07]
|   |   |--- noise_flatness >  0.00
|   |   |   |--- value: [0.01, 0.01, 0.01]

```
