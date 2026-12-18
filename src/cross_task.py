"""
Cross-task experiment: reading <-> interview, with the recording-setup control.

Three training sources, each the same CNN with the same training code (train.py):
  R  reading speech
  I  interview, participant turns
  X  interview, interviewer-side audio (no participant voice; the control)

Every trained model is scored on the held-out speakers of ALL three sets, giving
a 3 x 3 grid (rows = trained on, columns = tested on). Diagonal = within-task.
Key cells:
  R -> I   the cross-task question
  R -> X   does a reading model also "recognise" audio with no participant in it?
  X -> R   does a model that never heard a participant classify reading speech?
           If yes, the recording-setup confound spans both tasks.

Splits: my speaker folds (spk_fold, StratifiedGroupKFold on speaker). A test
speaker is held out of training in BOTH tasks. Validation (early stopping) is a
stratified 20% of the source task's training speakers. Normalization is fit on
the source training files only and applied unchanged to every test set: the
target task is never seen before testing.

Input: CMN + Mel bins < 4 kHz for both tasks (Exp 2 / Exp 3 setting), 4 s crops.
Interview files: the same 115 as Exp 3 (29_PF42_3 dropped, < 4 s interviewer audio).

    python ~/voice-project/src/cross_task.py --seeds 1 --epochs 2   # smoke test
    python ~/voice-project/src/cross_task.py                        # full run
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from dataset import (CROP, EVAL_HOP, EVAL_BATCH_SIZE, build_loaders,
                     check_no_leakage, load_reading_manifest, load_specs,
                     make_split, EvalWindows)
from interview_control import load_interview_manifest, load_arms
from model import get_device
from train import fit_and_score, eval_recordings, metrics, MAX_EPOCHS, PATIENCE

ROOT = os.path.expanduser("~/voice-project")
RES_DIR = os.path.join(ROOT, "results")
SETS = ["R", "I", "X"]
NAMES = {"R": "reading", "I": "interview (participant)", "X": "interviewer-side"}


def load_sets():
    rd = load_reading_manifest()
    iv = load_interview_manifest()
    arms = load_arms(iv)
    ok = [all(arms[a][s].shape[1] >= CROP for a in ("participant", "interviewer"))
          for s in iv["stem"]]
    iv = iv[ok].reset_index(drop=True)

    dfs, specs = {}, {}
    dfs["R"] = rd
    specs["R"] = load_specs(rd, features="cmn", max_hz=4000)
    dfs["I"] = iv
    specs["I"] = {s: arms["participant"][s] for s in iv["stem"]}
    dfs["X"] = iv
    specs["X"] = {s: arms["interviewer"][s] for s in iv["stem"]}

    for k in SETS:
        d = dfs[k].copy()
        d["fold_id"] = d["spk_fold"].astype(int)     # speaker folds, not corpus folds
        dfs[k] = d
    # same speaker -> same fold and label in both tasks
    both = pd.concat([dfs["R"], dfs["I"]])
    g = both.groupby("speaker").agg(nf=("fold_id", "nunique"), nl=("label", "nunique"))
    assert (g.nf == 1).all() and (g.nl == 1).all(), "speaker fold/label mismatch across tasks"
    return dfs, specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--sources", nargs="+", default=SETS, choices=SETS)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    device = get_device()
    dfs, specs = load_sets()
    print(f"device: {device.type} | seeds {args.seeds} | speaker folds (spk_fold)")
    for k in SETS:
        d = dfs[k]
        print(f"  {k} {NAMES[k]:24s} {len(d):3d} files (HC {(d.label == 0).sum()} / "
              f"PT {(d.label == 1).sum()})")

    all_m, all_p = [], []
    t0 = time.time()
    for src in args.sources:
        print(f"\n######## TRAIN ON {src} ({NAMES[src]}) ########")
        for seed in range(args.seeds):
            for k in range(1, 6):
                torch.manual_seed(seed * 100 + k)
                np.random.seed(seed * 100 + k)
                tr, va, te = make_split(dfs[src], k)
                test_spk = set(pd.concat([dfs[t][dfs[t].fold_id == k] for t in SETS]).speaker)
                assert not (set(tr.speaker) | set(va.speaker)) & test_spk, "test speaker in training"

                d = build_loaders(tr, va, te, specs[src], CROP, EVAL_HOP)
                _, _, model = fit_and_score(d, k, seed, device, args.epochs,
                                            args.patience, return_model=True)
                for tgt in SETS:
                    tdf = dfs[tgt][dfs[tgt].fold_id == k].reset_index(drop=True)
                    check_no_leakage(tr, va, tdf)
                    dl = DataLoader(EvalWindows(tdf, specs[tgt], d["mean"], d["std"],
                                                hop=EVAL_HOP, crop=CROP),
                                    batch_size=EVAL_BATCH_SIZE, shuffle=False)
                    probs, labels = eval_recordings(model, dl, device)
                    m = metrics(probs, labels)
                    m.update(src=src, tgt=tgt, seed=seed, fold=k, n_test=len(labels))
                    all_m.append(m)
                    all_p.append(pd.DataFrame({
                        "src": src, "tgt": tgt, "seed": seed, "fold": k,
                        "stem": tdf.stem, "speaker": tdf.speaker,
                        "label": labels.astype(int), "prob": probs}))
            s = pd.DataFrame([x for x in all_m if x["src"] == src and x["seed"] == seed])
            cells = "  ".join(f"->{t} auc {s[s.tgt == t].auc.mean():.3f}" for t in SETS)
            print(f"seed {seed}: {cells}   ({(time.time() - t0) / 60:.1f} min)", flush=True)

    res = pd.DataFrame(all_m)
    preds = pd.concat(all_p, ignore_index=True)
    res.to_csv(os.path.join(RES_DIR, f"cnn_cross_task{args.tag}_summary.csv"), index=False)
    preds.to_csv(os.path.join(RES_DIR, f"cnn_cross_task{args.tag}_preds.csv"), index=False)

    print(f"\n=== CROSS-TASK, CMN <4 kHz, {args.seeds} seeds x 5 speaker folds ===")
    print("rows = trained on, columns = tested on. Mean per-fold metric, then pooled AUC.")
    print(f"{'train -> test':16s} {'acc':>6s} {'bal':>6s} {'f1':>6s} {'auc':>6s} "
          f"{'pooled':>7s}  sd(acc, seeds)")
    for src in args.sources:
        for tgt in SETS:
            r = res[(res.src == src) & (res.tgt == tgt)].groupby("seed")[
                ["acc", "bal_acc", "f1", "auc"]].mean()
            pooled = np.mean([roc_auc_score(g.label, g.prob) for _, g in
                              preds[(preds.src == src) & (preds.tgt == tgt)].groupby("seed")])
            print(f"{src} -> {tgt}{' (within)' if src == tgt else '':10s}  "
                  f"{r.acc.mean():6.3f} {r.bal_acc.mean():6.3f} {r.f1.mean():6.3f} "
                  f"{r.auc.mean():6.3f} {pooled:7.3f}  {r.acc.std():.3f}")

    # Do two models agree speaker by speaker? (paired by speaker across tasks, averaged over seeds)
    wide = preds.groupby(["src", "tgt", "speaker"]).prob.mean().unstack([0, 1])
    wide.columns = [f"{a}->{b}" for a, b in wide.columns]
    print("\ncorrelation of per-speaker predictions (averaged over seeds):")
    print(wide.corr().round(2))
    print(f"\ntotal time: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
