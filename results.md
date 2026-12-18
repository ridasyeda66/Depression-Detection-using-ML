# Androids Corpus — Results Log

## Dataset

- 118 speakers, 228 recordings, 8.97 hours
- Reading: 112 files (54 HC / 58 PT), mean 50.3s, range 32.8-84.2s
- Interview: 116 files (52 HC / 64 PT), mean 229.8s, range 70.6-579.4s
- 110 speakers appear in both tasks
- Labels: clinician diagnosis (P/C in filename, matches HC/PT directory, 0 mismatches)

## Folds

- `fold`: corpus-provided, built per task independently. Clean within task
(0 speakers spanning folds in either task), but 85 speakers land in different
folds across tasks. Use for within-task replication only.
- `spk_fold`: my own, StratifiedGroupKFold on speaker, seed 42. 0 leakage.
Use for pooled or cross-task work.

---



## Exp 1: Reading task, openSMILE, logistic regression

**Date:** 2026-09-13

Features: opensmile `emobase` Functionals, 988 features, on 16kHz resampled audio.
Note: corpus ships `Androids.conf` = IS09 Emotion Challenge (384 feats) + pitchJitter.
`emobase` is close but NOT identical, so this is not an exact replication.

Model: StandardScaler + LogisticRegression(C=0.1, max_iter=2000), corpus 5-fold.


| Fold     | Acc               | F1        | AUC       |
| -------- | ----------------- | --------- | --------- |
| 1        | 0.913             | 0.923     | 0.962     |
| 2        | 0.783             | 0.839     | 0.900     |
| 3        | 0.773             | 0.737     | 0.863     |
| 4        | 0.864             | 0.857     | 0.983     |
| 5        | 0.909             | 0.833     | 0.895     |
| **mean** | **0.848 ± 0.060** | **0.838** | **0.921** |


Majority baseline: 0.518

### Validity checks

- Demographics-only (age + gender, RF): **0.509** — no confound
- Age: 47.07 (HC) vs 47.36 (PT), effectively identical
- Gender: 42F/12M HC, 38F/20M PT — mild skew, not driving result
- Permutation test (200 perms): null mean 0.492, sd 0.056, max 0.626, **p = 0.0050**
  - Real result sits ~6.3 SD above null mean

**Finding:** With lexical content held constant (all speakers read the same Aesop
text), acoustic features alone separate diagnosed depressed speakers from controls
at 84.8%. Not explained by age or gender.

---



## To do

- [x] CNN from scratch on reading (Exp 2, below)
- [ ] (optional, future comparison only) wav2vec2 / XLS-R embeddings, same files, same folds
- [x] Interview task (Exp 3, with interviewer-side control)
- [x] Cross-task: train reading → test interview, and reverse, using `spk_fold` (Exp 4)



## CNN arm, step 1: log-Mel cache

**Date:** 2026-09-15

- 112 reading files -> data/logmel/reading/*.npy, float32 (64, T)

- 16 kHz, n_fft 400, hop 160, 64 Mel (50-8000 Hz), log(mel + 1e-6)

- Edge trim top_db=40: mean 0.01 s removed, max 0.48 s

- Frames: min 3284, median 4837, max 8416. No NaN/inf. All files >= 400 frames.

- No normalization at this stage (fit on training folds later)

- Visual note: example PT file (49_PM31_3) looks like it has a higher noise floor

  than example HC (39_CM27_3). One pair only, separate color scales. Revisit in

  the silence-only confound check.

---

## CNN arm, steps 2-4: loader, model, first full run

**Date:** 2026-09-20

- `src/dataset.py`: corpus fold = test; inner stratified 20% val split (seed 42) for
  early stopping; per-Mel-bin normalization fit on training files only; hard asserts
  that train/val/test speakers are disjoint. Train: 8 random 4 s crops per recording
  per epoch, SpecAugment (2 freq masks <= 8 bins, 2 time masks <= 40 frames), +/-6 dB
  gain. Eval: 4 s windows, 2 s hop, probabilities averaged per recording.
- Fold test sets are unbalanced (fold 2: 5 HC / 18 PT; fold 5: 15 HC / 7 PT), so the
  per-fold majority rate ranges 0.55-0.78. Lead with AUC and balanced accuracy.
- `src/model.py`: 4 x [Conv3x3, BN, ReLU, MaxPool2], widths 16/32/64/128, mean over
  frequency, mean+std pooling over time, FC 256->64->1. **114,145 params**, from scratch.
- `src/train.py`: BCEWithLogits (pos_weight per fold), AdamW lr 1e-3 wd 1e-2, batch 32,
  max 80 epochs, patience 15 on recording-level val loss, threshold 0.5.
  Settings fixed before seeing test results; not tuned afterwards.

| Model (reading, corpus folds) | Acc | Bal acc | F1 | AUC | Pooled AUC |
| --- | --- | --- | --- | --- | --- |
| openSMILE + LR (Exp 1) | 0.848 | - | 0.838 | 0.921 | - |
| CNN, raw log-Mel, 5 seeds | 0.871 (sd seeds 0.021) | 0.887 | 0.871 | 0.970 | 0.956 |

Red flag: 6 of 25 fold/seed runs had AUC = 1.000 (recounted 2026-12-18; earlier notes said 5). Led to the confound checks below.

---

## Recording-setup (channel) confound

**Date:** 2026-09-20

**Noise-floor probe** (`src/probe_noisefloor.py`): per-bin 5th-percentile log-Mel
(64 numbers per file, roughly the background noise), same LR + folds.
Acc **0.759**, AUC **0.876**, pooled 0.836 (majority 0.518). Broadband level alone is
at chance (AUC 0.43/0.57): the signal is in the spectral shape, not the loudness.

**Diagnosis** (`src/diagnose_noisefloor.py`):
- Signal strongest above 4 kHz: mean |AUC-0.5| 0.208 (>4 kHz) vs 0.101 (0.3-4 kHz)
  vs 0.034 (<300 Hz). PT files have a quieter high-frequency floor.
- Survives on verified silence (frames >= 35 dB below speech peak, 63 files):
  AUC 0.838.
- Not pause behaviour: pause fraction HC 0.056 vs PT 0.059, AUC 0.517.
- Labels come from folder (dir_group HC/PT = label exactly), consistent with the
  two groups being collected as separate batches.

**Audit of original files** (`src/audit_audio.py`): all 112 are 44.1 kHz mono
PCM_16 WAV, so no format/codec difference. But:

| | HC | PT |
| --- | --- | --- |
| effective bandwidth (Hz) | 11887 | 9694 |
| RMS level (dB) | -28.45 | -31.04 |
| peak amplitude | 0.55 | 0.44 |

Bandwidths overlap heavily (HC 1120-21598 Hz, PT 2584-15009 Hz): a shift, not a split.
The corpus paper describes "in the wild" laptop recordings, matched on age, gender and
education, but not on hardware. Most likely explanation: different microphones /
distance / rooms between the groups.

**Correction attempts** (`src/channel_correct.py`, same probe after each):

| Input | 5th pct, all bins | 5th pct, <4 kHz | silence, all bins | silence, <4 kHz |
| --- | --- | --- | --- | --- |
| raw | 0.836 | 0.820 | 0.828 | 0.825 |
| CMN (per-file mean removed) | 0.692 | **0.618** | 0.671 | **0.612** |
| CMVN | 0.834 | 0.826 | 0.672 | 0.663 |

(pooled out-of-fold AUC; 0.5 = no leak). CMN + <4 kHz is the best correction but
does not reach 0.5. CMVN makes it worse (rescales the quiet high bins where the
channel lives); dropped.

---

## Exp 2: Reading-task CNN after channel correction

**Date:** 2026-12-08

Same model, training settings, folds and seeds. Only the input changed:
CMN per file + Mel bins below 4 kHz (49 of 64; parameter count unchanged, 114,145).
Pauses kept (they are a candidate depression marker). Options added to
`dataset.py` / `train.py` (`--features cmn --max-hz 4000`); defaults reproduce the
original run exactly.

Control: the same CNN trained on **silent frames only** (`--frames silence`;
1 s crops from the joined silent frames, 63 files with >= 1 s of silence, same splits
with short files removed after splitting).

| Model | Files | Acc | Bal acc | F1 | AUC | Pooled AUC |
| --- | --- | --- | --- | --- | --- | --- |
| CNN, raw | 112 | 0.871 | 0.887 | 0.871 | 0.970 | 0.956 |
| **CNN, CMN <4 kHz** | 112 | **0.820** (sd seeds 0.045) | 0.838 | 0.816 | 0.912 | 0.895 |
| CNN, silence only, CMN <4 kHz | 63 | 0.704 | 0.743 | 0.730 | 0.815 | 0.778 |

Same 63 files for all three (fair comparison):

| Model | Acc | Pooled AUC |
| --- | --- | --- |
| CNN, raw | 0.848 | 0.940 |
| CNN, CMN <4 kHz | 0.851 | 0.899 |
| CNN, silence only | 0.705 | 0.778 |

Correlation of per-file predictions, corrected vs silence-only: 0.64.

**Findings:**
- Correction costs the CNN ~0.05 accuracy / ~0.06 pooled AUC. It is now at the level
  of the (uncorrected) openSMILE baseline.
- A CNN extracts far more recording-setup information from silence (0.778) than the
  linear probe did (0.612). CMN removes only part of the confound for a CNN.
- Speech beats silence by ~0.15 accuracy on the same files, but silence-only gets only
  a few seconds of audio per file (median 4.5 s) vs 30-80 s of speech, so the gap is not
  clean evidence of depression markers. Exp 2c tests this: with equal audio the gap disappears.
- Seed variance doubled (0.021 -> 0.045); fold 5 unstable (acc 0.50 and 0.64 on two seeds).

Files: `results/cnn_reading_cmn_lt4k_*.csv`, `results/cnn_reading_cmn_lt4k_silence_*.csv`,
logs `results/log_cnn_cmn_lt4k*.txt`.

---

## Exp 3: Interview task, participant vs interviewer-side audio (control)

**Date:** 2026-12-10

`src/logmel_interview.py`: full-interview log-Mels (no edge trim, so timestamps stay
aligned), split with `interview_timedata.csv` into participant turns (match the
`audio_clip` files exactly) and everything else. The non-participant audio is 83%
speech-like frames: most likely the interviewer, on the same microphone in the same room.

- Participant audio per file: mean 190.5 s. Non-participant: mean 39.3 s
  (**HC 60.1 s vs PT 22.4 s**: the two groups' interviews differ in how much the
  other side talks).

`src/interview_control.py`: same CNN, same training code as `train.py` (shared
`fit_and_score`), CMN + <4 kHz, 4 s crops, corpus interview folds, 5 seeds.
115 files (52 HC / 63 PT; 29_PF42_3 dropped, < 4 s of interviewer audio). Majority 0.548.

| Input | Acc | Bal acc | F1 | AUC | Pooled AUC | sd acc (seeds) |
| --- | --- | --- | --- | --- | --- | --- |
| Participant speech | 0.845 | 0.853 | 0.842 | 0.923 | 0.900 | 0.026 |
| **Interviewer-side audio only** | **0.965** | 0.966 | 0.964 | **0.993** | **0.991** | 0.009 |
| Participant, cut to interviewer length | 0.776 | 0.786 | 0.766 | 0.905 | 0.867 | 0.058 |

Correlation of per-file predictions: interviewer vs participant 0.74.

Rough pitch check (librosa yin, louder frames): median F0 of the interviewer side
HC 194 Hz vs PT 230 Hz (PT IQR 141-252, wider). F0 alone AUC 0.645. Suggests different
interviewers for the two groups, but this is a crude measure.

**Findings:**
- Audio that contains no participant speech identifies the group almost perfectly
  (AUC 0.99), better than the participant's own speech, with the same amount of audio.
- So the interview recordings carry group identity in the recording context
  (room, microphone, likely the interviewer), and a CNN picks it up easily.
- Interview-task accuracy from any audio model on this corpus cannot be attributed
  to depression markers without controlling for this. The same applies to
  reading -> interview transfer.
- Consistent with the reading-task finding (Exp 2): the groups appear to have been
  recorded in systematically different settings.

Note: wall-clock time 23 h because the Mac slept mid-run; compute was ~25 min.
Files: `results/cnn_interview_control_*.csv`, `results/interview_segments.csv`,
log `results/log_cnn_interview_control.txt`.

---

## Exp 4: Cross-task transfer, reading <-> interview, with interviewer-side control

**Date:** 2026-12-18

`src/cross_task.py`: same CNN and training code (`fit_and_score`, now with
`return_model=True`), CMN + <4 kHz, 4 s crops, 5 seeds. **Speaker folds (`spk_fold`)**:
a test speaker is absent from training in both tasks. Three sources, each model scored
on the held-out speakers of all three sets. Normalization fit on source training files
only. R = reading (112), I = interview participant (115), X = interviewer-side (115).

| Train -> test | Acc | Bal acc | F1 | AUC | Pooled AUC | sd acc (seeds) |
| --- | --- | --- | --- | --- | --- | --- |
| R -> R (within) | 0.815 | 0.818 | 0.798 | 0.893 | 0.900 | 0.016 |
| **R -> I** | 0.777 | 0.761 | 0.818 | **0.871** | 0.877 | 0.014 |
| R -> X | 0.610 | 0.577 | 0.720 | 0.710 | 0.703 | 0.037 |
| I -> R | 0.725 | 0.730 | 0.683 | 0.823 | 0.820 | 0.012 |
| I -> I (within) | 0.806 | 0.799 | 0.832 | 0.885 | 0.859 | 0.031 |
| I -> X | 0.652 | 0.617 | 0.757 | 0.819 | 0.789 | 0.015 |
| X -> R | 0.483 | 0.500 | 0.000 | 0.739 | 0.713 | 0.000 |
| X -> I | 0.483 | 0.528 | 0.091 | 0.771 | 0.737 | 0.013 |
| X -> X (within) | 0.942 | 0.940 | 0.948 | 0.992 | 0.989 | 0.020 |

Within-group rank correlation (Spearman, per speaker, averaged over seeds; removes
agreement that comes only from both models predicting the label):

| Pair | HC | PT |
| --- | --- | --- |
| R->I vs R->X (reading model on a speaker's interview vs on its interviewer audio) | 0.80 | 0.69 |
| R->I vs R->R | 0.80 | 0.76 |
| I->R vs X->R | 0.61 | 0.72 |

X-model outputs on participant speech are near 0 for almost everyone (X->R mean prob
HC 0.002, PT 0.022), so its accuracy is at chance (predicts all HC), but its ranking
(AUC 0.74 / 0.77) is well above chance.

**Findings:**
- Reading -> interview transfer looks strong (AUC 0.871, close to within-task 0.885-0.893);
  interview -> reading is weaker (0.823).
- The reading model also ranks interviewer-side audio above chance (R->X 0.710), though
  much less than participant speech (0.871).
- Within a single group, the reading model's score on a speaker's interview tracks its
  score on that interview's interviewer-side audio (rho 0.69-0.80). Much of what the
  reading model reacts to in an interview is a property of the recording, shared by
  both voices, not only the participant.
- A model that never heard a participant ranks reading speech by group (X->R AUC 0.739).
  The setup information is shared across the two tasks (reading and interview of a
  speaker were most likely recorded on the same setup).
- So the cross-task transfer cannot be attributed to depression markers. Within-task
  numbers on speaker folds are slightly lower than on corpus folds (R 0.893 vs 0.912,
  I 0.885 vs 0.923).

Files: `results/cnn_cross_task_*.csv`, log `results/log_cnn_cross_task.txt`.

---

## Noise-floor shape by group (figures)

**Date:** 2026-12-18

`paper/make_fig_extra.py`. Mean per-band noise floor (5th-percentile log-Mel energy,
raw reading files): HC is above PT in every band, by 0.3 dB (low bands) up to 5.2 dB
(high bands). Per file, the low-band level (bands < ~1.3 kHz) barely separates the groups
(AUC 0.54); the high bands (~3-7.6 kHz) do so moderately (0.69); the tilt (high minus low)
does so best (AUC 0.82; median HC -7.6 dB, PT -10.2 dB). So the group difference is
spectral shape, consistent with the probe result that broadband level is at chance.
Figures: `paper/figures/{spectrograms,noise_floor,xlsr_vs_cnn}.pdf`.

---

## Exp 1b: openSMILE baseline on channel-corrected audio

**Date:** 2026-12-18

`src/baseline_corrected.py`: the CNN's correction cannot be applied to openSMILE
functionals, so it is applied to the audio before extraction. `cmn_lt4k` = per-file
spectral equalization (each STFT bin's mean log-magnitude removed, original phase,
inverse STFT; n_fft 400, hop 160) then resampled to 8 kHz (nothing above 4 kHz).
`lt4k` = low-pass only. Same model, folds, settings as Exp 1; predictions now saved.

| Variant | Acc (sd folds) | F1 | AUC | Pooled AUC |
| --- | --- | --- | --- | --- |
| raw (reproduces Exp 1) | 0.848 (0.060) | 0.838 | 0.921 | 0.914 |
| < 4 kHz only | 0.840 (0.085) | 0.834 | 0.929 | 0.917 |
| **CMN-equalized + < 4 kHz** | **0.804** (0.083) | 0.807 | **0.893** | 0.883 |

Low-pass alone costs the baseline nothing; the equalization costs ~0.04 acc / 0.03 AUC.
Corrected CNN (0.820, AUC 0.912) vs corrected baseline: no significant difference (below).

Files: `results/baseline_corrected_*.csv`, `data/feats_reading_smile_{raw,lt4k,cmn_lt4k}.csv`.

---

## Exp 2c: speech vs silence with equal audio per file (reading)

**Date:** 2026-12-18

`src/reading_matched.py`. In Exp 2b the speech CNN saw 30-80 s per file and the
silence CNN only a few seconds, so "speech beats silence" could just mean "more audio
wins". Here, on the same 63 files, the speech arm gets the file's non-silent frames cut
to exactly the number of silent frames that file has (median 4.5 s). Both: CMN < 4 kHz,
1 s crops, same corpus folds, splits, model, training code, 5 seeds (via
`train.run_fold(..., frames="silence")`). The silence arm reproduces Exp 2b exactly.

| Input (63 files, equal frames per file) | Acc | Bal acc | F1 | AUC | Pooled AUC | sd acc |
| --- | --- | --- | --- | --- | --- | --- |
| Silence only | 0.704 | 0.743 | 0.730 | 0.815 | 0.778 | 0.044 |
| Speech, matched length | 0.661 | 0.706 | 0.679 | 0.812 | 0.725 | 0.052 |

Correlation of per-file predictions: 0.64. Paired difference (speech - silence) in pooled
AUC: -0.054 [-0.160, +0.058], not significant.

**Finding:** with the same amount of audio, speech is no better than silence. The Exp 2b
gap (~15 points) came from the amount of audio. On this corpus there is no evidence that
the corrected CNN uses information in speech beyond what silence (the recording setup)
carries. With 63 files the interval is wide, so a small speech advantage cannot be ruled out.
(Correction to earlier notes: the silence arm has a median of 4.5 s per file, not 1-3 s.)

Files: `results/cnn_reading_matched_*.csv`, log `results/log_cnn_reading_matched.txt`.

---

## Exp 5: pretrained comparison, wav2vec2 XLS-R 300M (frozen)

**Date:** 2026-12-18

`src/pretrained.py`. Does a large pretrained speech model fall for the same confound?
XLS-R 300M (torchaudio `WAV2VEC2_XLSR_300M`, self-supervised, 128 languages incl.
Italian), frozen. Fixed before any result: layer 12 of 24, per-file mean + std over
time (2048 values), StandardScaler + LogisticRegression(C=0.1) (the baseline's
classifier), corpus folds. One deterministic run (no seeds). Each arm's audio is cut
out of the recording *before* the model hears it, so a silence embedding cannot use
context from nearby speech. Corrected = audio CMN (as Exp 1b) + low-pass < 4 kHz.
Same files as the matching CNN experiments. Embedding: 13.5 min on MPS.

| Input | n | Acc | Bal acc | AUC (fold mean) | Pooled AUC [95% CI] | CNN pooled (same input) |
| --- | --- | --- | --- | --- | --- | --- |
| Reading, raw | 112 | 0.830 | 0.832 | 0.936 | 0.916 [0.862, 0.961] | 0.956 |
| Reading, corrected | 112 | 0.812 | 0.813 | 0.908 | 0.886 [0.820, 0.942] | 0.895 |
| Reading, silence only | 63 | 0.540 | 0.539 | 0.612 | 0.573 [0.432, 0.715] (n.s.) | 0.778 |
| Reading, speech at silence length | 63 | 0.667 | 0.662 | 0.798 | 0.727 [0.597, 0.843] | 0.725 |
| Interview, participant | 115 | 0.843 | 0.844 | 0.940 | 0.937 [0.889, 0.971] | 0.900 |
| Interview, interviewer side | 115 | 0.983 | 0.984 | 0.997 | **0.992 [0.973, 1.000]** | 0.991 |
| Interview, participant matched length | 115 | 0.887 | 0.893 | 0.978 | 0.973 [0.945, 0.993] | 0.867 |

Paired (pooled AUC): XLS-R corrected vs CNN corrected -0.009 [-0.082, +0.068] (tied);
XLS-R raw vs corrected +0.030 [+0.011, +0.052]; interviewer vs participant
+0.055 [+0.020, +0.101]; interviewer vs participant matched +0.018 [-0.007, +0.048] (n.s.);
speech matched vs silence +0.155 [+0.009, +0.297] (p = 0.017, borderline).
Per-file correlation participant vs interviewer: 0.76.

Layer sweep (sensitivity only, `results/xlsr_layer_sweep.csv`): interviewer side
0.983-0.996 at **every** layer; reading silence 0.46-0.67 at every layer.

**Findings:**
- The confound is not specific to the small CNN. The pretrained model identifies the
  group from audio containing no participant speech at AUC 0.992, again higher than
  from the participant's own speech, at every layer.
- On corrected reading speech, XLS-R and the from-scratch CNN are tied (0.886 vs 0.895).
- XLS-R cannot read the setup from short stretches of near-silence (0.573, not above
  chance), unlike the CNN (0.778). So the silence control is weak *for this model*: it
  was trained on speech, and silence gives it little to work with. Its speech beats its
  silence (+0.155, borderline), but that does not show depression information: the
  interviewer-side control shows it reads the setup readily from speech-like audio.
- Unexplained: participant speech cut to the interviewer length (0.973; the first part
  of the participant's turns) scores higher than all of it (0.937). For the CNN it was
  lower. Not interpreted further.

Files: `results/xlsr_{summary,preds}.csv`, `results/xlsr_layer_sweep.csv`, log `results/log_xlsr.txt`.

---

## Statistics: bootstrap 95% CIs

**Date:** 2026-12-18

`src/bootstrap_ci.py`, from saved predictions (no retraining). Resampling unit =
recording, stratified by class, 2000 resamples, a fixed seed per test (adding a test
never changes another); statistic = pooled AUC per seed, averaged over seeds.
p = share of resamples at or below chance (or at or below 0 for differences);
"< 0.001" = none of 2000. Log: `results/log_bootstrap_ci.txt`.

| Model / control | n | Pooled AUC [95% CI] |
| --- | --- | --- |
| Baseline, raw | 112 | 0.914 [0.862, 0.962] |
| Baseline, corrected | 112 | 0.883 [0.820, 0.938] |
| Noise-floor probe | 112 | 0.836 [0.755, 0.902] |
| CNN reading, raw | 112 | 0.956 [0.921, 0.981] |
| CNN reading, CMN < 4 kHz | 112 | 0.895 [0.836, 0.948] |
| CNN reading, silence only | 63 | 0.778 [0.666, 0.880] |
| CNN reading, speech matched to silence | 63 | 0.725 [0.601, 0.839] |
| Interview, participant | 115 | 0.900 [0.839, 0.950] |
| Interview, interviewer-side | 115 | 0.991 [0.979, 1.000] |
| Interview, participant matched length | 115 | 0.867 [0.799, 0.922] |
| Cross R->R / R->I / R->X | 112/115/115 | 0.900 [0.842, 0.950] / 0.877 [0.814, 0.933] / 0.703 [0.617, 0.785] |
| Cross I->R / I->I / I->X | 112/115/115 | 0.820 [0.745, 0.885] / 0.859 [0.787, 0.924] / 0.789 [0.708, 0.865] |
| Cross X->R / X->I / X->X | 112/115/115 | 0.713 [0.627, 0.795] / 0.737 [0.652, 0.816] / 0.989 [0.975, 0.998] |

All above chance, p <= 0.001.

Paired differences (same recordings):

| A vs B | Diff [95% CI] | p |
| --- | --- | --- |
| CNN CMN vs silence only (63 files, unequal audio) | +0.120 [+0.037, +0.218] | 0.001 |
| Speech matched vs silence only (63 files, equal audio) | -0.054 [-0.160, +0.058] | 0.82 (n.s.) |
| CNN raw vs CNN CMN | +0.060 [+0.027, +0.098] | < 0.001 |
| CNN CMN vs baseline corrected | +0.013 [-0.060, +0.082] | 0.37 (n.s.) |
| CNN raw vs baseline raw | +0.041 [-0.000, +0.086] | 0.026 (borderline) |
| Interviewer-side vs participant | +0.091 [+0.041, +0.152] | < 0.001 |
| Interviewer-side vs participant matched | +0.124 [+0.068, +0.194] | < 0.001 |
| R->I vs R->X | +0.174 [+0.116, +0.237] | < 0.001 |
| R->R vs R->I (109 speakers in both) | +0.026 [-0.016, +0.073] | 0.11 (n.s.) |

**Findings:**
- Every control is significantly above chance, including the weakest (R->X, CI 0.62-0.79).
- The interviewer-side advantage over participant speech is significant.
- The CNN's edge over the baseline on raw input is borderline (CI touches 0); after
  correction of both, they are tied: the CNN's raw advantage may itself partly be channel.
- Speech beats silence only when it gets more audio; with equal audio they are tied (Exp 2c).
- XLS-R (Exp 5): tied with the corrected CNN; interviewer side beats participant
  (+0.055 [+0.020, +0.101]); its speech vs silence gap (+0.155 [+0.009, +0.297]) is borderline.
- Reading -> interview loss vs within-reading is not significant; R->I is significantly
  above R->X (participant speech carries more than the interviewer side to a reading model).
