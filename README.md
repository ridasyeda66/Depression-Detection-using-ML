# Depression detection from speech: a from-scratch CNN and the recording-setup confound

Code for the experiments on the [Androids corpus](https://github.com/androidscorpus/data)
(Tao, Esposito & Vinciarelli, Interspeech 2023). A 114,145-parameter log-Mel CNN is
trained from scratch to separate clinically diagnosed depressed speakers (PT) from
healthy controls (HC), next to an openSMILE + logistic regression baseline. Every
result is paired with a recording-setup control (noise floor, silence-only,
interviewer-side audio), because the two groups turn out to have been recorded
in systematically different conditions.

Full results with numbers: [`results.md`](results.md).

## Setup

Python 3.12. Tested on macOS (Apple silicon, PyTorch MPS); CPU and CUDA also work.

```bash
conda create -n ml python=3.12
conda activate ml
pip install -r requirements.txt
```

The corpus is **not included** (its licence allows academic, non-commercial use and
forbids redistribution). Request it from the corpus authors and unzip it to
`data/Androids-Corpus/` so that `data/Androids-Corpus/Reading-Task/audio/{HC,PT}/*.wav`,
`Interview-Task/audio/...`, `fold-lists.csv` and `interview_timedata.csv` exist.

All scripts use paths under `~/voice-project/`. Clone or copy the project there, or
change `ROOT` at the top of each script.

## Run everything, in order

| Step | Command (`python src/...`) | What it does | Output |
| --- | --- | --- | --- |
| 1 | `manifest.py` | Index all WAVs, parse labels from file names | `data/manifest.csv` |
| 2 | `folds.py` | Attach the corpus folds | `data/manifest_folds.csv` |
| 3 | `speaker_folds.py` | Add speaker folds (`spk_fold`, same fold in both tasks) | same file |
| 4 | `resample.py` | Resample to 16 kHz mono | `data/wav16/` |
| 5 | `features_smile.py`, `model_reading.py` | **Exp 1**: openSMILE baseline, demographics check, permutation test | printed |
| 6 | `logmel.py` | Log-Mel cache, reading task | `data/logmel/reading/` |
| 7 | `train.py` | **Exp 2a**: CNN, raw input, 5 seeds x 5 folds | `results/cnn_reading_*` |
| 8 | `audit_audio.py`, `probe_noisefloor.py`, `diagnose_noisefloor.py`, `channel_correct.py` | Recording-setup analysis and correction choice | `results/audio_audit.csv`, `noisefloor_*.csv`, `channel_correction.csv` |
| 9 | `train.py --features cmn --max-hz 4000` and `... --frames silence` | **Exp 2b**: corrected CNN and silence-only control | `results/cnn_reading_cmn_lt4k*` |
| 10 | `reading_matched.py` | **Exp 2c**: speech vs silence with equal audio per file | `results/cnn_reading_matched_*` |
| 11 | `baseline_corrected.py` | **Exp 1b**: baseline on channel-corrected audio | `results/baseline_corrected_*` |
| 12 | `logmel_interview.py`, then `interview_control.py` | **Exp 3**: interview, participant vs interviewer-side audio | `results/cnn_interview_control_*` |
| 13 | `cross_task.py` | **Exp 4**: reading <-> interview transfer with controls | `results/cnn_cross_task_*` |
| 13b | `pretrained.py` | **Exp 5**: frozen XLS-R 300M under the same controls (downloads 1.2 GB weights once; ~14 min on Apple MPS) | `results/xlsr_*` |
| 14 | `bootstrap_ci.py` | 95% bootstrap CIs and paired tests from saved predictions | `results/bootstrap_ci.csv` |
| 15 | `paper/make_fig_auc.py` and `paper/make_fig_extra.py` | Figures | `paper/figures/` |

Smoke tests: `train.py --seeds 1 --epochs 5`, `interview_control.py --seeds 1 --epochs 3`,
`cross_task.py --seeds 1 --epochs 2`. `python src/dataset.py` runs the split and
leakage self-test.

## Code layout

- `src/dataset.py`: splits (speaker-disjoint, asserted), training-fold normalization,
  random 4 s crops with SpecAugment and gain, sliding-window evaluation, input variants
  (raw / CMN, frequency cut, silence-only).
- `src/model.py`: the CNN (4 conv blocks 16/32/64/128, frequency mean, time mean+std
  pooling, FC 256-64-1).
- `src/train.py`: training loop shared by every CNN experiment (`fit_and_score`):
  AdamW, weighted BCE, early stopping on recording-level validation loss.

## Design rules

- The main model is trained from scratch; pretrained models are a possible later
  comparison only.
- No pitch shift, tempo change, pause removal or cross-class mixing in augmentation.
- Settings fixed before seeing test results; the test fold is scored once.
- Every new result is reported next to a recording-setup control.
