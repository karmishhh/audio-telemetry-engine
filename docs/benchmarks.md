# Benchmarks and findings

Everything here was measured on an M1 MacBook Air (8 GB), CPU only, unless stated. Raw tables live in [`benchmarks/`](../benchmarks/).

## Speech enhancement quality and speed

Machine: `arm64 / Darwin 24.6.0`, CPU only. Clean speech: 20 s of read English speech; 10 noise conditions. RTF = median of 3 warm runs.

| Backend | Native SR | Alg. latency | RTF (CPU) | SI-SDRi | DNSMOS SIG | BAK | OVRL |
|---|---|---|---|---|---|---|---|
| noisy input | – | – | – | 0.00 | 2.84 | 1.71 | 1.77 |
| gtcrn | 16 kHz | 32 ms | 0.042 | +8.07 | 2.93 | 3.83 | 2.61 |
| rnnoise | 48 kHz | 20 ms | 0.065 | +8.68 | 3.10 | 4.04 | 2.84 |
| deepfilternet3 (PyTorch) | 48 kHz | 40 ms | 0.029 | +10.07 | 3.20 | 4.05 | 2.93 |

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

These were run with the PyTorch DeepFilterNet3; the ONNX streaming version used today matches it to 63 dB SNR but runs one frame at a time (RTF ≈ 0.05 on one core).

Takeaways:
- **DeepFilterNet3 is the best and the fastest on this CPU.** It has the highest SI-SDRi (+10.1 dB) and OVRL (2.93) at RTF 0.029, which is roughly 35× real-time on an M1 Air.
- **RNNoise has the lowest latency** (20 ms end-to-end) and takes 5–12 dB off stationary noise. Its weakest case is babble at 10 dB (+4.6 dB).
- **GTCRN is a ~535 KB ONNX model with no PyTorch.** It gives up about 2 dB SI-SDRi against DFN3 on average. On babble at 10 dB it is the best of the three, and on white noise it is level with DFN3 in SI-SDRi.
- **Every backend still improves G.711 telephony audio**, even though each was trained on wideband speech.
- Absolute DNSMOS values are low because the clean reference is a single read-speech recording.

Reproduce with `make testdata && make bench`. These numbers are from one machine and one speaker; treat them as relative.

## Does enhancement help speech recognition? (ASR-in-the-loop)

The table above measures how *good* the audio sounds. A pre-ASR pipeline cares about how *recognisable* it is, so `scripts/asr_benchmark.py` feeds every front-end's output to **Whisper `base.en`** (faster-whisper, int8, greedy) and scores word error rate.

Setup: 60 LibriSpeech test-clean utterances (40 speakers, 9 min) × 22 conditions × 4 front-ends = 5,280 decodes. Conditions: 4 real MS-SNSD noise types (air-con, babble, typing, vacuum) at 0/5/10/20 dB, plus an 8 kHz G.711 μ-law channel. Corpus WER with utterance-bootstrap CIs; full table in [`benchmarks/asr_base.en.md`](../benchmarks/asr_base.en.md).

| Pooled over 20 noisy conditions | WER | Δ vs raw (95 % CI) | conditions significantly better |
|---|---|---|---|
| raw (no enhancement) | **12.6 %** | – | – |
| GTCRN | 17.4 % | +4.8 pp (+4.2 … +5.4) | 0 / 20 |
| DeepFilterNet3 | 18.9 % | +6.3 pp (+5.1 … +8.4) | 0 / 20 |
| RNNoise | 21.1 % | +8.5 pp (+6.8 … +10.8) | 0 / 20 |

- **For Whisper, denoising never helped.** No enhancer improved WER significantly in any condition, and most made it significantly worse. The damage grows as SNR drops: babble at 5 dB goes from 19 % to 32–41 %. On μ-law telephony even *clean* speech degrades (DFN3: 3.9 % → 8.0 %).
- **Perceived quality does not predict recognisability.** When an enhancer raised DNSMOS OVRL by more than 0.3, WER still got worse **49 %** of the time (Spearman ρ between ΔMOS and ΔWER = +0.18). A pipeline that picks an enhancer by MOS will pick the wrong one.
- **Why:** Whisper was trained on 680k hours of noisy web audio, so it is already noise-robust. Denoisers remove speech energy along with the noise and add artefacts it has never seen. This matches the published finding that front-end enhancement tends to hurt large robust ASR models unless the two are trained jointly.

### The router: `enhancer="auto"`

`auto` decides per input from the pre-diagnostics the pipeline already computes. Its inputs are SNR, noise variability (std of a minimum-statistics noise-floor track) and noise flatness, which separate stationary from impulsive noise, plus bandwidth and speech ratio. The decision is a shallow regression tree that predicts ΔWER for each enhancer (`scripts/train_router.py`, exported as plain JSON with no ML runtime). It enhances only when the predicted gain exceeds 0.5 pp, and every decision returns the readable rule path that produced it.

| Policy (cross-validated) | WER all | WER noisy | unseen noise type (LONO) |
|---|---|---|---|
| always raw | 11.79 | 12.58 | 12.58 |
| always GTCRN / DFN3 / RNNoise | 16.20 / 17.73 / 19.55 | 17.37 / 18.92 / 21.09 | same |
| **router** | **11.79** | **12.58** | **12.58** |
| oracle (best per input) | 9.86 | 10.54 | 10.54 |

Trained on Whisper's numbers, the router learns **"leave the audio alone"** in every leaf. That is the right answer: it avoids the 4.8–8.5 pp loss of any fixed enhancer choice. Adding DNSMOS as an input changed nothing.

The oracle row shows ~2 pp of per-input headroom, but these acoustic features can't predict where it is. That gain comes from utterance-level luck, not from a noise condition. The router is trained per ASR model (`router.json` records which one), so the same machinery applies unchanged to a less robust recogniser where enhancement does pay off.

### Dry/wet blending: enhancement with little or no ASR penalty

The cheapest fix for enhancement artefacts is to mix some raw audio back in: `w·enhanced + (1−w)·raw`. The enhancers are delay-compensated, so the two signals are sample-aligned. Re-running the 12 noisy conditions at 5 and 10 dB (wideband and telephony) with w = 0.25 and 0.5 (another 5,040 decodes; full table in [`benchmarks/blend_base.en.md`](../benchmarks/blend_base.en.md)):

| Pooled, 12 noisy conditions | WER | Δ vs raw (95 % CI) | sig. better / worse |
|---|---|---|---|
| raw | 9.33 % | – | – |
| **DFN3 w = 0.25** | **9.00 %** | **−0.33 pp (−0.56 … −0.10)** | 1 / 0 |
| RNNoise w = 0.25 | 9.07 % | −0.26 pp (−0.52 … −0.01) | 0 / 0 |
| GTCRN w = 0.25 | 9.15 % | −0.18 pp (−0.44 … +0.07) | 1 / 0 |
| *any enhancer, w = 0.5* | 9.05–9.29 % | −0.28 … −0.03 pp | ≤ 1 / ≤ 1 |
| *any enhancer, w = 1* | 14.4–17.0 % | +5.1 … +7.7 pp | 0 / 10–11 |

- **Blending removes nearly all of the penalty.** At w = 0.25 no enhancer is significantly worse than raw in any condition. At w = 0.5 one is (DFN3, babble at 10 dB, +1.0 pp), compared with 10–11 of 12 noisy conditions at w = 1.
- **A light mix is not a reliable gain.** DFN3 and RNNoise at w = 0.25 cut pooled `base.en` WER by about 0.3 pp with a CI excluding zero, but several variants were compared and the gain did not replicate on `large-v3-turbo` (further down). Use blending because it does no measurable harm, not to improve recognition.
- **The control is `enhancer_mix`** (batch `PipelineConfig` and live `StreamConfig`; switchable mid-stream with `{"type":"config","enhancer_mix":0.25}`; a 25/50/100 % control in the Studio). Use 1.0 for listening and about 0.25 when the output goes to a recogniser. The live mix delays the raw signal by each stream's own lag (GTCRN 256, RNNoise 960 samples), and a test checks the blend is exact to the sample.

### Does a stronger recogniser change the answer? (`large-v3-turbo`)

No. The same 60 utterances and the 12 noisy conditions both models share (5 and 10 dB wideband, 10 dB telephony), full table in [`benchmarks/asr_large-v3-turbo.md`](../benchmarks/asr_large-v3-turbo.md):

| Pooled, 12 noisy conditions | `base.en` WER | vs raw | `large-v3-turbo` WER | vs raw | turbo: sig. better / worse |
|---|---|---|---|---|---|
| raw (no enhancement) | **9.33 %** | – | **2.95 %** | – | – |
| GTCRN | 14.38 % | ×1.54 | 5.00 % | ×1.70 | 0 / 12 |
| DeepFilterNet3 | 16.99 % | ×1.82 | 6.72 % | ×2.28 | 0 / 11 |
| RNNoise | 16.19 % | ×1.74 | 6.96 % | ×2.36 | 0 / 12 |

- **The model matters more than the front-end.** Moving from `base.en` to `large-v3-turbo` on raw audio removes 6.4 pp of WER. Every enhancer then gives 2.1–4.0 pp back.
- **The penalty shrinks in points but not in proportion.** Full enhancement still multiplies the larger model's errors by 1.7–2.4.
- **A router trained on this model has nothing to gain either**: 2.95 % on noisy audio, equal to raw, and no better than raw over all units (2.75–2.81 % vs 2.75 %). The shipped `router.json` is still the `base.en` one.

Blending at w = 0.25 on the same model and conditions ([`benchmarks/blend_large-v3-turbo.md`](../benchmarks/blend_large-v3-turbo.md)):

| Pooled, 12 noisy conditions | WER | Δ vs raw (95 % CI) | sig. better / worse |
|---|---|---|---|
| raw | 2.95 % | – | – |
| DFN3 w = 0.25 | 2.88 % | −0.07 pp (−0.15 … +0.01) | 0 / 0 |
| GTCRN w = 0.25 | 2.93 % | −0.02 pp (−0.09 … +0.05) | 2 / 0 |
| RNNoise w = 0.25 | 2.93 % | −0.02 pp (−0.11 … +0.07) | 1 / 0 |

The 25 % mix is neutral here: the penalty disappears and so does the small `base.en` gain. All three pooled CIs include zero, and the few per-condition wins are uncorrected for 36 comparisons.

Backend caveat: `base.en` ran on CPU (int8) and `large-v3-turbo` on the Apple GPU (float16) through CTranslate2's experimental Metal backend. That backend intermittently returns `!!!!…`; the benchmark detects this, reloads the model and decodes again. In a CPU re-decode of 24 randomly sampled rows, 22 transcripts were identical and errors were 19 (CPU) vs 16 (GPU) in 458 words. On the six highest-error rows only one was identical (86 vs 94 errors in 126 words). The GPU results are repeatable (80 of 80 raw rows re-decoded in a fresh process were identical), so blend-vs-raw comparisons across runs are valid, but they can differ from CPU. Treat differences of a few tenths of a point on this model as unresolved until repeated on CPU.

Reproduce (about 85 min on an M1 Air):

```bash
make setup setup-dfn && uv pip install -e ".[eval]" && .venv/bin/python scripts/fetch_eval_data.py
.venv/bin/python scripts/asr_benchmark.py --asr base.en --n 60 --workers 3
.venv/bin/python scripts/asr_report.py --asr base.en && .venv/bin/python scripts/train_router.py --asr base.en
.venv/bin/python scripts/asr_benchmark.py --asr base.en --n 60 --quick --blend 0.25,0.5 --workers 3
.venv/bin/python scripts/blend_report.py --asr base.en
```

Larger model (about 8 h on the M1 GPU; resumable; `--out` keeps the shipped router intact):

```bash
.venv/bin/python scripts/asr_benchmark.py --asr large-v3-turbo --device mps --n 60 --quick
.venv/bin/python scripts/asr_report.py --asr large-v3-turbo
.venv/bin/python scripts/train_router.py --asr large-v3-turbo --out models/router/router_large-v3-turbo.json
.venv/bin/python scripts/asr_benchmark.py --asr large-v3-turbo --device mps --n 60 --quick --blend 0.25
.venv/bin/python scripts/blend_report.py --asr large-v3-turbo
```

## Does enhancement help VAD or diarization? (it hurts ASR)

Enhancement costs Whisper accuracy (earlier in this page), so is it worth running for segmentation? 30 synthetic conversations (LibriSpeech test-clean, 2–4 speakers, 8 turns, about 51 s each) × 18 conditions (clean, 4 noises at 10/5/0 dB, G.711 telephony) × 7 front-ends. Ground truth comes from who-speaks-when by construction and the energy of the *clean* signal, never from a VAD. VAD thresholds are tuned on a separate split (dev-clean, no shared speakers). CIs use a session-level bootstrap, Bonferroni-corrected. Full tables: [`benchmarks/segmentation.md`](../benchmarks/segmentation.md).

**VAD (noisy conditions, balanced error at the shipped 0.5 threshold):**

| Front-end | raw | GTCRN 100% | RNNoise 25% | RNNoise 100% | DFN3 25% | DFN3 100% |
|---|---|---|---|---|---|---|
| error | 8.8 | 8.8 | 7.8 (−1.0) | **6.2 (−2.7)** | 7.8 (−1.1) | **4.9 (−3.9)** |
| AUC | 0.963 | 0.971 | 0.970 | 0.979 | 0.969 | 0.980 |

Fully enhanced audio clearly helps VAD in noise, and costs at most 0.1 pt on clean audio. GTCRN is the exception: on babble it raises false alarms (+3 to +7 pts), because it keeps the background talkers.

**Diarization (noisy conditions, DER %):**

| Front-end | count given: both stages enhanced | count given: enhance for VAD only | count estimated: both enhanced | count estimated: VAD only |
|---|---|---|---|---|
| raw | 27.0 | 27.0 | 38.1 | 38.1 |
| RNNoise 25% | 25.5 (−1.5) | 25.9 (−1.1) | 38.1 (0.0) | 37.5 (−0.6) |
| RNNoise 100% | 34.5 (**+7.6 worse**) | **24.1 (−2.8)** | **31.7 (−6.4)** | 36.2 (−1.9) |
| DFN3 100% | 31.0 (**+4.0 worse**) | 25.3 (−1.7) | 32.1 (−5.9) | 37.1 (−0.9) |

The answer depends on whether the speaker count is known:

- **Count given:** enhanced audio blurs the speaker embeddings, and confusion rises from 13.5% to about 21–25%. The best setup runs VAD on enhanced audio and speaker embeddings on raw audio. The pipeline now does this (batch and live sessions).
- **Count estimated (the default):** in noise, the raw clusterer over-counts badly (+2.7 speakers on average, exact count in only 6% of sessions). Enhancement removes noise "speakers" (+0.7 with RNNoise), which outweighs the blurrier embeddings. This probably says more about the 0.6 clustering threshold, which was never tuned for noise, than about enhancement. The threshold has since been retuned and a merge pass added (further down); these tables were run before that, and with the new clustering raw audio is better in both modes, so the diarizer now always uses it.
- **25% blends** are safe for both stages but gain little.

Notes:

- The threshold tuned for VAD error *raises* DER (more misses), so keep 0.5 when diarizing.
- Trimming turns to VAD speech looks like +4 pts DER, but that is a scoring convention: the reference counts pauses under 0.5 s as speech. Without that bridging, trimmed and untrimmed DER are equal (24.4 vs 24.8).

Caveats:

- Synthetic, with no overlapping speech, and a few noise clips shared between the tuning and test splits.
- Babble is real speech, so a VAD "false alarm" there means detecting background talkers.
- Test speakers recur across sessions, so CIs are somewhat optimistic.
- Real meetings change part of this picture: see the AMI results below.

```bash
python scripts/segmentation_benchmark.py --workers 3   # ≈ 5 h on an M1 Air; resumable
python scripts/segmentation_report.py                  # ≈ 40 s, re-scores stored model outputs
```

## The same question on real meetings (AMI)

We repeated the test on real audio: the 16 AMI test meetings (9.1 h). They were recorded by one table microphone, with 3–4 speakers, real crosstalk (4–30% of speech overlaps), room echo and room noise. The reference is pyannote's standard `only_words` setup. Full tables: [`benchmarks/segmentation_ami.md`](../benchmarks/segmentation_ami.md).

| | raw | RNNoise 25% | RNNoise 100% | DFN3 100% |
|---|---|---|---|---|
| VAD balanced error | 13.2 | 12.0 (−1.2) | **11.4 (−1.8)** | **11.5 (−1.7)** |
| DER, count given, both stages enhanced | 49.3 | 48.9 | 54.5 (+5.2) | 49.7 (+0.4) |
| DER, count given, enhance for VAD only | 49.3 | 47.6 (−1.7) | **46.8 (−2.5)** | **47.2 (−2.1)** |
| DER, count estimated, diarizer on that audio, untrimmed | 26.2 | 25.9 (−0.3) | 37.0 (**+10.8 worse**) | 34.2 (**+8.0 worse**) |

What carried over from the synthetic test, and what didn't:

- **Confirmed: with the count given, match voices on raw audio.** Enhancing only the VAD's input beats enhancing both stages.
- **Reversed: with the count estimated, match voices on raw audio too.** The synthetic gain came from enhancement removing noise "speakers" at the old 0.6 threshold; on AMI the clusterer then over-counted regardless (about +115 clusters per meeting, DER ≈ 72%). After the [speaker-count fix](#estimating-the-speaker-count), raw audio is clearly best (last row of the table). The noisy synthetic sessions agree: 21.3% DER on raw vs 39.2% (RNNoise 100%) and 24.9% (DFN3 100%), from `scripts/count_on_enhanced.py`. So the diarizer now always uses raw audio.
- **DFN3 used to erase speech on quiet recordings; fixed.** Three of the four meeting series sit at −38 to −47 dBFS (LibriSpeech is around −18), and DFN3 silenced most of their speech: VAD error 27.9%, DER ≈ 99% on TS3003. DFN3 now raises quiet input so its loud frames sit at −20 dBFS (at most +30 dB) and restores the original level afterwards. On AMI that took VAD error from 27.9% to 11.5% (level with RNNoise) and DER, count given, enhance for VAD only, from 68.8% to 47.2%. The DFN3 numbers in the synthetic and ASR sections above were measured before this fix; most of that audio is already louder than −20 dBFS, so little should change. RNNoise is unaffected by level.
- **Trimming turns to VAD speech hurts on real meetings.** Silero misses 23% of far-field speech at 0.5. Untrimmed DER is 39.2%, against 49.3% trimmed, and no threshold closes the gap (0.1 gives 40.2%). On the synthetic set trimming was neutral. The pipeline no longer trims. The tables above still score the trimmed variant, which is what was shipped when they were run.
- **Absolute DER is high.** Published single-microphone AMI results for pyannote 3.1 are in the 20s. Ours, with the count given and untrimmed, is 39.2% with no collar (33.5% with a 0.25 s collar). The sherpa-onnx pipeline doesn't model overlapping speech well, so overlap shows up as misses.

Caveats:

- 16 meetings in 4 series that share speakers, so CIs are optimistic.
- GTCRN was not run on AMI.
- The DFN3 level fix and the trimming thresholds were checked after seeing the results, so treat them as findings to confirm, not tuned settings. The speaker-count settings were chosen with one meeting series held out at a time (further down), but the raw-vs-enhanced choice for estimated counts was made on these same meetings plus the synthetic test set.

```bash
python scripts/ami_benchmark.py --prepare   # needs data/ami/{parquet,rttm,uem}; see below
python scripts/ami_benchmark.py --workers 3 # ≈ 4 h on an M1 Air; resumable
python scripts/ami_report.py                # ≈ 1 min
```

The data comes in two parts:

- **Audio:** `sdm/test-*.parquet` from the Hugging Face dataset `diarizers-community/ami`, in `data/ami/parquet/`.
- **Reference:** `only_words/rttms/test/*.rttm` and `uems/test/*.uem` from [pyannote/AMI-diarization-setup](https://github.com/pyannote/AMI-diarization-setup) (Apache-2.0), in `data/ami/rttm/` and `data/ami/uem/`.

The AMI Meeting Corpus is © the AMI Consortium and is used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See Carletta et al., *The AMI Meeting Corpus: a pre-announcement*, MLMI 2005/2006. We converted it to mono FLAC; no other changes.

## Estimating the speaker count

The estimated-count mode used to over-split badly: a 3–4 person AMI meeting came out as about 120 "speakers", and 51-second synthetic sessions as about 2.6 too many. The cause was the clustering threshold (0.6), and longer recordings split more, so no single threshold suits both: AMI wanted 1.1, where short sessions start merging real speakers.

The fix is a looser first pass plus a merge pass over whole clusters, whose averaged embeddings are steadier than per-window ones. Settings were tuned on the synthetic dev-clean split and on AMI with one meeting series held out at a time; every held-out series picked the same setting. Raw audio, no collar, speaker count not given ([`benchmarks/speaker_count.md`](../benchmarks/speaker_count.md)):

| | AMI DER | AMI extra speakers | synthetic test DER (held out) | synthetic exact count |
|---|---|---|---|---|
| old: threshold 0.6 | 68.7 % | +116 | 30.6 % | 7 % |
| threshold 0.9 only | 46.3 % | +36 | 19.0 % | 43 % |
| merge pass only (0.6) | 27.2 % | +13 | 28.6 % | 10 % |
| **shipped: 0.9 + merge** | **26.3 %** | **+4.5** | **18.9 %** | **43 %** |

Leave-one-series-out AMI DER for the held-out series: EN2002 31.9 %, ES2004 26.6 %, IS1009 19.3 %, TS3003 23.4 %.

- On AMI, estimating the count now *beats* giving it (26.3 % vs 39.2 %): with a fixed count, the clusterer has to force fragments of overlap and noise into real speakers.
- Run it on raw audio: on enhanced audio the estimated count is much worse (AMI 37.0 % with RNNoise 100 %, synthetic noisy 39.2 %); the pipeline does this automatically.
- The merge pass does nothing measurable on short clips (it neither helps nor hurts) and costs one extra embedding per 6 s of speech, about 10–15 % more diarization time.
- The count is still rarely exact on meetings: a few minor clusters (over 2 % of speech each) survive. The DER impact is small.
- Trade-off: two near-identical voices can merge. In the test suite, two macOS TTS female voices become one speaker at the new defaults (they were separate at 0.6).

```bash
python scripts/threshold_sweep.py run --set calib && python scripts/threshold_sweep.py run --set test
python scripts/threshold_sweep.py run --set ami --thresholds 0.9 1.0 1.1   # ≈ 2 h on an M1 Air
python scripts/threshold_sweep.py embed --set ami --threshold 0.9           # one per (set, threshold)
python scripts/threshold_sweep.py report > benchmarks/speaker_count.md
```
