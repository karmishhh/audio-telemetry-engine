# Enhancement router — Whisper `large-v3-turbo`

840 (utterance, condition) units, 4 noise types. Corpus WER (%) of each policy; *routed* policies are cross-validated (never scored on the data they were trained on).

| Policy | all units | noisy only | LONO (unseen noise type) |
|---|---|---|---|
| always raw (no enhancement) | 2.75 | 2.95 | 2.95 |
| always gtcrn | 4.54 | 5.00 | 5.00 |
| always rnnoise | 6.24 | 6.96 | 6.96 |
| always deepfilternet3 | 6.07 | 6.72 | 6.72 |
| **router (cheap)** | 2.81 | 2.95 | 2.95 |
| **router (with + dnsmos)** | 2.75 | 2.95 | 2.95 |
| oracle (best per input, unattainable) | 2.30 | 2.48 | 2.48 |

Deployed feature set: **cheap** (DNSMOS features change LONO WER by -0.00 pp). Leaf values = predicted ΔWER for [GTCRN, RNNoise, DFN3]:

```
|--- noise_floor_dbfs <= -38.10
|   |--- noise_flatness <= 0.00
|   |   |--- noise_floor_dbfs <= -47.38
|   |   |   |--- value: [0.01, 0.00, 0.03]
|   |   |--- noise_floor_dbfs >  -47.38
|   |   |   |--- value: [0.03, 0.03, 0.03]
|   |--- noise_flatness >  0.00
|   |   |--- noise_floor_dbfs <= -70.53
|   |   |   |--- value: [0.01, 0.02, 0.02]
|   |   |--- noise_floor_dbfs >  -70.53
|   |   |   |--- value: [0.00, 0.00, 0.00]
|--- noise_floor_dbfs >  -38.10
|   |--- noise_flatness <= 0.01
|   |   |--- noise_variability_db <= 1.42
|   |   |   |--- value: [0.04, 0.02, 0.04]
|   |   |--- noise_variability_db >  1.42
|   |   |   |--- value: [0.04, 0.04, 0.10]
|   |--- noise_flatness >  0.01
|   |   |--- noise_flatness <= 0.02
|   |   |   |--- value: [0.00, 0.00, 0.00]
|   |   |--- noise_flatness >  0.02
|   |   |   |--- value: [0.02, 0.07, 0.04]

```
