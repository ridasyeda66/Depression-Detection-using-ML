"""
Exp 2c: fair speech vs silence comparison on the reading task.

In Exp 2b the silence-only CNN saw 1-3 s per file while the speech CNN saw 30-80 s,
so "speech beats silence" could just mean "more audio wins". Here both arms get
the SAME number of frames per file:

  silence         the file's silent frames (>= 35 dB below its speech level), joined
                  (identical to Exp 2b's silence-only control, re-run here)
  speech_matched  the file's non-silent frames, joined, cut to the same number of
                  frames as that file's silence

Both: CMN over the whole recording, Mel bins < 4 kHz, 1 s crops (1 s hop at test),
same 63 files (>= 1 s of silence), same corpus folds, splits, model, training code
and seeds as Exp 2b (train.run_fold with frames="silence" handles crop size and
the post-split file filter identically for both arms).

    python ~/voice-project/src/reading_matched.py
"""
import os
import time

import librosa
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from dataset import (FMAX, FMIN, N_MELS, SIL_CROP, load_reading_manifest,
                     silence_mask)
from model import get_device
from train import MAX_EPOCHS, PATIENCE, run_fold

ROOT = os.path.expanduser("~/voice-project")
RES = os.path.join(ROOT, "results")
ARMS = ["silence", "speech_matched"]


def build(df):
    keep = librosa.mel_frequencies(n_mels=N_MELS, fmin=FMIN, fmax=FMAX) < 4000
    out = {a: {} for a in ARMS}
    for stem, p in zip(df.stem, df.npy):
        S = np.load(p)
        V = (S - S.mean(axis=1, keepdims=True))[keep]
        sil = silence_mask(S)
        n = int(sil.sum())
        out["silence"][stem] = np.ascontiguousarray(V[:, sil], dtype=np.float32)
        speech = V[:, ~sil]
        assert speech.shape[1] >= n, f"{stem}: less speech than silence"
        out["speech_matched"][stem] = np.ascontiguousarray(speech[:, :n], dtype=np.float32)
    return out


def main():
    device = get_device()
    df = load_reading_manifest()
    specs = build(df)
    n_ok = sum(specs["silence"][s].shape[1] >= SIL_CROP for s in df.stem)
    secs = np.array([specs["silence"][s].shape[1] for s in df.stem]) / 100
    print(f"device {device.type} | files with >= 1 s silence: {n_ok} | "
          f"frames per file (both arms): median {np.median(secs[secs >= 1]):.1f} s")

    all_m, all_p = [], []
    t0 = time.time()
    for arm in ARMS:
        for seed in range(5):
            for k in range(1, 6):
                m, p = run_fold(k, seed, df, device, MAX_EPOCHS, PATIENCE,
                                specs=specs[arm], frames="silence")
                m["arm"], p["arm"] = arm, arm
                all_m.append(m)
                all_p.append(p)
            s = pd.DataFrame([x for x in all_m if x["arm"] == arm and x["seed"] == seed])
            print(f"{arm:15s} seed {seed}: acc {s.acc.mean():.3f} auc {s.auc.mean():.3f} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    res, preds = pd.DataFrame(all_m), pd.concat(all_p, ignore_index=True)
    res.to_csv(os.path.join(RES, "cnn_reading_matched_summary.csv"), index=False)
    preds.to_csv(os.path.join(RES, "cnn_reading_matched_preds.csv"), index=False)

    print(f"\n=== READING, speech vs silence, equal frames per file, 5 seeds ===")
    for arm in ARMS:
        r = res[res.arm == arm].groupby("seed")[["acc", "bal_acc", "f1", "auc"]].mean()
        pooled = np.mean([roc_auc_score(g.label, g.prob)
                          for _, g in preds[preds.arm == arm].groupby("seed")])
        print(f"{arm:15s} n={preds[preds.arm == arm].stem.nunique()} acc {r.acc.mean():.3f} "
              f"bal {r.bal_acc.mean():.3f} f1 {r.f1.mean():.3f} auc {r.auc.mean():.3f} "
              f"pooled {pooled:.3f} sd(acc) {r.acc.std():.3f}")
    w = preds.groupby(["arm", "stem"]).prob.mean().unstack(0)
    print(f"correlation of per-file predictions: {w.corr().iloc[0, 1]:.2f}")


if __name__ == "__main__":
    main()
