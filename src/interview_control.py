"""
Interview task: participant speech vs interviewer-side audio, same CNN.

Three inputs, all from the same recordings, the same 115 files and the same folds:
  participant  : the participant's turns (from interview_timedata.csv)
  interviewer  : everything outside those turns. Same microphone and room,
                 but not the participant's voice. Whatever the CNN scores here
                 comes from the recording setup (and the interviewer), not
                 from the participant's speech.
  participant_matched : the participant's turns cut to the same number of
                 seconds as that file's interviewer audio, so the comparison
                 with "interviewer" is not won just by having more audio.

Input processing is the corrected setting from the reading task: CMN over
the whole recording, Mel bins below 4 kHz, 4 s crops. Model, training and
early stopping are identical to train.py (shared code). Corpus interview
folds; one interview per speaker, so a file split is a speaker split.

    python ~/voice-project/src/logmel_interview.py     # once, builds the cache
    python ~/voice-project/src/interview_control.py --seeds 1 --epochs 3   # smoke test
    python ~/voice-project/src/interview_control.py    # full run
"""
import argparse
import os
import time

import librosa
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from dataset import (CROP, EVAL_HOP, N_MELS, FMIN, FMAX,
                     build_loaders, make_split, parse_fold)
from model import get_device
from train import fit_and_score, MAX_EPOCHS, PATIENCE

ROOT = os.path.expanduser("~/voice-project")
MANIFEST = os.path.join(ROOT, "data", "manifest_folds.csv")
LOGMEL_DIR = os.path.join(ROOT, "data", "logmel", "interview")
RES_DIR = os.path.join(ROOT, "results")
MAX_HZ = 4000
ARMS = ["participant", "interviewer", "participant_matched"]


def load_interview_manifest():
    m = pd.read_csv(MANIFEST)
    r = m[m["task"] == "interview"].copy().reset_index(drop=True)
    assert len(r) == 116, f"expected 116 interview files, got {len(r)}"
    assert r["speaker"].is_unique, "interview task should have one file per speaker"
    r["fold_id"] = r["fold"].apply(parse_fold)
    assert set(r["fold_id"]) == {1, 2, 3, 4, 5}
    r["label"] = r["label"].astype(int)
    return r


def load_arms(df):
    keep = librosa.mel_frequencies(n_mels=N_MELS, fmin=FMIN, fmax=FMAX) < MAX_HZ
    arms = {a: {} for a in ARMS}
    for stem in df["stem"]:
        S = np.load(os.path.join(LOGMEL_DIR, stem + ".npy"))
        turns = np.load(os.path.join(LOGMEL_DIR, stem + "_turns.npy"))
        V = (S - S.mean(axis=1, keepdims=True))[keep]      # CMN over the whole recording
        part, other = V[:, turns], V[:, ~turns]
        arms["participant"][stem] = np.ascontiguousarray(part)
        arms["interviewer"][stem] = np.ascontiguousarray(other)
        arms["participant_matched"][stem] = np.ascontiguousarray(
            part[:, :max(other.shape[1], CROP)])
    return arms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    args = ap.parse_args()

    device = get_device()
    df = load_interview_manifest()
    arms = load_arms(df)

    # Same file set for every arm: drop files too short in ANY arm
    ok = [all(arms[a][s].shape[1] >= CROP for a in ARMS) for s in df["stem"]]
    dropped = df.loc[~np.array(ok), "stem"].tolist()
    df = df[ok].reset_index(drop=True)
    print(f"device: {device.type} | seeds {args.seeds} | files {len(df)} "
          f"(HC {int((df.label == 0).sum())} / PT {int((df.label == 1).sum())}) "
          f"| dropped {dropped}")
    for a in ARMS:
        secs = np.array([arms[a][s].shape[1] for s in df["stem"]]) / 100
        print(f"  {a:20s} audio per file: mean {secs.mean():6.1f} s, min {secs.min():5.1f} s")

    all_m, all_p = [], []
    t0 = time.time()
    for arm in args.arms:
        specs = arms[arm]
        print(f"\n######## ARM: {arm} ########")
        for seed in range(args.seeds):
            for k in range(1, 6):
                torch.manual_seed(seed * 100 + k)
                np.random.seed(seed * 100 + k)
                tr, va, te = make_split(df, k)
                d = build_loaders(tr, va, te, specs, CROP, EVAL_HOP)
                m, p = fit_and_score(d, k, seed, device, args.epochs, args.patience)
                m["arm"], p["arm"] = arm, arm
                all_m.append(m)
                all_p.append(p)
            s = pd.DataFrame([x for x in all_m if x["arm"] == arm and x["seed"] == seed])
            print(f"seed {seed}: acc {s.acc.mean():.3f}  bal {s.bal_acc.mean():.3f}  "
                  f"auc {s.auc.mean():.3f}   ({(time.time() - t0) / 60:.1f} min)")

    res = pd.DataFrame(all_m)
    preds = pd.concat(all_p, ignore_index=True)
    res.to_csv(os.path.join(RES_DIR, "cnn_interview_control_summary.csv"), index=False)
    preds.to_csv(os.path.join(RES_DIR, "cnn_interview_control_preds.csv"), index=False)

    print(f"\n=== INTERVIEW, CMN <4 kHz, {args.seeds} seeds x 5 folds, "
          f"{len(df)} files ===")
    print(f"{'arm':22s} {'acc':>6s} {'bal':>6s} {'f1':>6s} {'auc':>6s} {'pooled':>7s}  sd(acc, seeds)")
    for arm in args.arms:
        r = res[res.arm == arm].groupby("seed")[["acc", "bal_acc", "f1", "auc"]].mean()
        pooled = np.mean([roc_auc_score(g.label, g.prob)
                          for _, g in preds[preds.arm == arm].groupby("seed")])
        print(f"{arm:22s} {r.acc.mean():6.3f} {r.bal_acc.mean():6.3f} {r.f1.mean():6.3f} "
              f"{r.auc.mean():6.3f} {pooled:7.3f}  {r.acc.std():.3f}")
    maj = max((df.label == 0).mean(), (df.label == 1).mean())
    print(f"majority baseline: {maj:.3f}")

    if len(args.arms) > 1:
        wide = preds.groupby(["arm", "stem"]).prob.mean().unstack(0)
        print("\ncorrelation of per-file predictions between arms:")
        print(wide.corr().round(2))
    print(f"\ntotal time: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
