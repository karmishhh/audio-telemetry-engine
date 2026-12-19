# VAD and diarization on real meetings (AMI)

16 AMI test meetings (9.1 h; single distant microphone; 3–4 speakers; real overlap, reverberation and room noise) × 4 front-ends. Reference: pyannote AMI-diarization-setup `only_words`. Values in %, Δ vs raw in points. **Bold** = the CI excludes zero: meeting bootstrap, Bonferroni-corrected over 3 front-ends. Meetings come in series of 4 that share speakers, so the CIs are somewhat optimistic.

## VAD (shipped 0.5 threshold)

| Front-end | balanced error | AUC (higher is better) |
|---|---|---|
| raw | 13.2 | 0.952 |
| RNNoise 25% | 12.0 (**-1.2 better**) | 0.956 (**+0.004 better**) |
| RNNoise 100% | 11.4 (**-1.8 better**) | 0.957 (**+0.005 better**) |
| DFN3 100% | 11.5 (**-1.7 better**) | 0.957 (**+0.005 better**) |

| Front-end | miss | false alarm |
|---|---|---|
| raw | 23.4 | 3.0 |
| RNNoise 25% | 20.5 | 3.6 |
| RNNoise 100% | 18.2 | 4.5 |
| DFN3 100% | 19.3 | 3.8 |

## DER, speaker count given, no collar, overlap scored

| Front-end | both stages enhanced | enhance for VAD only | diarizer alone |
|---|---|---|---|
| raw | 49.3 | 49.3 | 39.2 |
| RNNoise 25% | 48.9 (-0.5) | 47.6 (**-1.7 better**) | 41.1 (+1.9) |
| RNNoise 100% | 54.5 (+5.2) | 46.8 (**-2.5 better**) | 49.5 (**+10.3 worse**) |
| DFN3 100% | 49.7 (+0.4) | 47.2 (**-2.1 better**) | 43.4 (+4.3) |

## DER, speaker count estimated, no collar, overlap scored

| Front-end | both stages enhanced | enhance for VAD only | diarizer alone |
|---|---|---|---|
| raw | 38.4 | 38.4 | 26.2 |
| RNNoise 25% | 36.3 (**-2.1 better**) | 36.4 (**-1.9 better**) | 25.9 (-0.3) |
| RNNoise 100% | 43.8 (**+5.4 worse**) | 35.4 (**-3.0 better**) | 37.0 (**+10.8 worse**) |
| DFN3 100% | 41.8 (+3.4) | 35.9 (**-2.5 better**) | 34.2 (**+8.0 worse**) |

## DER, speaker count given, 0.25 s collar

| Front-end | both stages enhanced | enhance for VAD only | diarizer alone |
|---|---|---|---|
| raw | 45.7 | 45.7 | 33.5 |
| RNNoise 25% | 45.0 (-0.6) | 43.9 (**-1.7 better**) | 35.3 (+1.8) |
| RNNoise 100% | 50.5 (+4.9) | 43.1 (**-2.6 better**) | 43.9 (+10.4) |
| DFN3 100% | 45.9 (+0.2) | 43.4 (**-2.3 better**) | 38.0 (+4.5) |

## DER, speaker count estimated, 0.25 s collar

| Front-end | both stages enhanced | enhance for VAD only | diarizer alone |
|---|---|---|---|
| raw | 32.8 | 32.8 | 18.3 |
| RNNoise 25% | 30.5 (**-2.3 better**) | 30.8 (**-2.0 better**) | 17.8 (-0.4) |
| RNNoise 100% | 38.1 (**+5.3 worse**) | 29.6 (**-3.2 better**) | 29.4 (**+11.2 worse**) |
| DFN3 100% | 36.7 (+3.9) | 30.1 (**-2.7 better**) | 27.4 (**+9.1 worse**) |

### Error breakdown, speaker count given, no collar, both stages enhanced

| Front-end | miss | false alarm | confusion | exact count (estimated) | count bias |
|---|---|---|---|---|---|
| raw | 29.9 | 2.3 | 17.2 | 0 % | +4.50 |
| RNNoise 25% | 28.0 | 2.3 | 18.6 | 0 % | +4.19 |
| RNNoise 100% | 35.6 | 1.5 | 17.4 | 0 % | +3.12 |
| DFN3 100% | 28.9 | 1.7 | 19.1 | 0 % | +4.44 |

## Trimming turns to VAD speech: DER by VAD threshold

Speaker count given, raw-audio turns, no collar. VAD on raw or RNNoise 100% audio.

| VAD threshold | VAD on raw | VAD on RNNoise 100% |
|---|---|---|
| 0.5 | 49.3 | 46.8 |
| 0.35 | 47.0 | 45.5 |
| 0.2 | 43.7 | 43.5 |
| 0.1 | 40.2 | 40.2 |
| not trimmed | 39.2 | |

## Per meeting: DER, count given, both stages enhanced, no collar

| Meeting | raw | RNNoise 25% | RNNoise 100% | DFN3 100% |
|---|---|---|---|---|
| EN2002a | 58.8 | 42.7 | 59.6 | 53.6 |
| EN2002b | 45.4 | 46.0 | 56.1 | 60.0 |
| EN2002c | 37.4 | 50.6 | 51.9 | 37.9 |
| EN2002d | 59.0 | 58.6 | 64.2 | 46.9 |
| ES2004a | 61.7 | 53.4 | 77.4 | 69.4 |
| ES2004b | 63.8 | 65.2 | 35.8 | 46.0 |
| ES2004c | 53.3 | 49.0 | 44.8 | 69.2 |
| ES2004d | 61.0 | 65.2 | 65.6 | 51.2 |
| IS1009a | 35.1 | 31.9 | 50.7 | 39.5 |
| IS1009b | 34.0 | 34.1 | 56.0 | 52.0 |
| IS1009c | 34.3 | 17.3 | 41.6 | 35.3 |
| IS1009d | 31.5 | 31.3 | 41.2 | 37.4 |
| TS3003a | 56.7 | 53.9 | 53.0 | 51.3 |
| TS3003b | 57.1 | 53.9 | 64.3 | 50.6 |
| TS3003c | 38.9 | 44.5 | 48.4 | 43.1 |
| TS3003d | 56.3 | 64.1 | 66.7 | 57.4 |

## Per meeting: DER, count given, enhance for VAD only, no collar

| Meeting | raw | RNNoise 25% | RNNoise 100% | DFN3 100% |
|---|---|---|---|---|
| EN2002a | 58.8 | 57.3 | 57.2 | 58.5 |
| EN2002b | 45.4 | 43.3 | 42.4 | 44.2 |
| EN2002c | 37.4 | 35.5 | 34.9 | 35.5 |
| EN2002d | 59.0 | 56.9 | 57.2 | 58.7 |
| ES2004a | 61.7 | 61.2 | 59.2 | 59.4 |
| ES2004b | 63.8 | 63.6 | 62.8 | 63.0 |
| ES2004c | 53.3 | 53.0 | 52.5 | 52.8 |
| ES2004d | 61.0 | 59.3 | 57.9 | 58.0 |
| IS1009a | 35.1 | 34.6 | 33.3 | 34.7 |
| IS1009b | 34.0 | 33.7 | 33.8 | 33.9 |
| IS1009c | 34.3 | 34.1 | 34.2 | 34.3 |
| IS1009d | 31.5 | 30.9 | 31.0 | 31.5 |
| TS3003a | 56.7 | 51.8 | 45.3 | 47.9 |
| TS3003b | 57.1 | 54.2 | 52.8 | 52.1 |
| TS3003c | 38.9 | 36.4 | 36.4 | 33.8 |
| TS3003d | 56.3 | 51.8 | 49.1 | 49.5 |

## Per meeting: DER, count estimated, both stages enhanced, no collar

| Meeting | raw | RNNoise 25% | RNNoise 100% | DFN3 100% |
|---|---|---|---|---|
| EN2002a | 43.5 | 43.1 | 58.1 | 52.8 |
| EN2002b | 40.8 | 41.0 | 51.0 | 47.0 |
| EN2002c | 40.3 | 38.3 | 44.7 | 38.8 |
| EN2002d | 48.7 | 44.2 | 55.1 | 49.5 |
| ES2004a | 51.7 | 48.6 | 56.5 | 55.3 |
| ES2004b | 30.1 | 29.1 | 35.7 | 46.3 |
| ES2004c | 32.5 | 30.9 | 43.5 | 42.4 |
| ES2004d | 45.9 | 43.5 | 60.9 | 50.0 |
| IS1009a | 35.1 | 35.9 | 33.9 | 38.8 |
| IS1009b | 22.0 | 21.0 | 22.3 | 20.9 |
| IS1009c | 16.3 | 16.2 | 20.0 | 17.5 |
| IS1009d | 27.0 | 26.8 | 29.7 | 29.3 |
| TS3003a | 57.5 | 51.2 | 47.3 | 50.0 |
| TS3003b | 37.2 | 32.1 | 32.5 | 30.0 |
| TS3003c | 38.8 | 36.0 | 40.7 | 37.5 |
| TS3003d | 49.7 | 45.4 | 54.8 | 59.0 |
