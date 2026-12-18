"""
CNN arm, step 4: train and evaluate on the reading task.

Per fold: train on random 4 s crops, early-stop on recording-level validation
loss, restore the best checkpoint, then score the test fold once by averaging
sliding-window probabilities per recording.

    python ~/voice-project/src/train.py --seeds 1 --epochs 5    # smoke test
    python ~/voice-project/src/train.py                         # full run
"""
import argparse
import copy
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix

from dataset import make_fold_data, load_reading_manifest, load_specs
from model import DepCNN, get_device

ROOT = os.path.expanduser("~/voice-project")
RES_DIR = os.path.join(ROOT, "results")

LR = 1e-3
WEIGHT_DECAY = 1e-2
MAX_EPOCHS = 80
PATIENCE = 15
THRESHOLD = 0.5


def eval_recordings(model, loader, device):
    """Average window probabilities within each recording."""
    model.eval()
    n = len(loader.dataset.stems)
    tot = np.zeros(n)
    cnt = np.zeros(n)
    with torch.no_grad():
        for x, _, r in loader:
            p = torch.sigmoid(model(x.to(device))).float().cpu().numpy()
            r = r.numpy()
            np.add.at(tot, r, p)
            np.add.at(cnt, r, 1)
    probs = tot / cnt
    labels = np.asarray(loader.dataset.labels, dtype=float)
    return probs, labels


def bce(probs, labels, eps=1e-7):
    p = np.clip(probs, eps, 1 - eps)
    return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))


def metrics(probs, labels, threshold=THRESHOLD):
    pred = (probs >= threshold).astype(int)
    y = labels.astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    return {
        "acc": float((pred == y).mean()),
        "bal_acc": float(np.nanmean([sens, spec])),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "auc": float(roc_auc_score(y, probs)) if len(set(y)) > 1 else np.nan,
        "sens": float(sens),
        "spec": float(spec),
    }


def run_fold(test_fold, seed, df, device, max_epochs, patience, verbose=False,
             specs=None, frames="all"):
    torch.manual_seed(seed * 100 + test_fold)
    np.random.seed(seed * 100 + test_fold)

    d = make_fold_data(test_fold, df, specs=specs, frames=frames)
    return fit_and_score(d, test_fold, seed, device, max_epochs, patience, verbose)


def fit_and_score(d, test_fold, seed, device, max_epochs, patience, verbose=False,
                  return_model=False):
    """Train on d's loaders, early-stop on validation, score the test fold once.
    Shared by the reading (train.py) and interview (interview_control.py) runs.
    Seed the RNGs before building d and calling this.
    return_model=True also returns the restored best model (cross_task.py)."""
    model = DepCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    lossfn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(d["pos_weight"], device=device)
    )

    best = {"loss": np.inf, "epoch": -1, "state": None}
    since = 0

    for epoch in range(max_epochs):
        model.train()
        for x, y, _ in d["train_loader"]:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = lossfn(model(x), y)
            loss.backward()
            opt.step()

        vp, vy = eval_recordings(model, d["val_loader"], device)
        vloss = bce(vp, vy)
        if verbose:
            print(f"    epoch {epoch:3d}  val_loss {vloss:.4f}")

        if vloss < best["loss"] - 1e-4:
            best = {
                "loss": vloss,
                "epoch": epoch,
                "state": copy.deepcopy(model.state_dict()),
            }
            since = 0
        else:
            since += 1
            if since >= patience:
                break

    model.load_state_dict(best["state"])

    # test fold touched exactly once
    tp_, ty = eval_recordings(model, d["test_loader"], device)
    m = metrics(tp_, ty)
    m.update({
        "fold": test_fold,
        "seed": seed,
        "best_epoch": best["epoch"],
        "val_loss": best["loss"],
        "epochs_run": epoch + 1,
        "n_test": len(ty),
    })

    preds = pd.DataFrame({
        "seed": seed,
        "fold": test_fold,
        "stem": d["test_df"]["stem"],
        "speaker": d["test_df"]["speaker"],
        "label": ty.astype(int),
        "prob": tp_,
    })
    if return_model:
        return m, preds, model
    return m, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--fold", type=int, default=None, help="run one fold only")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--features", choices=["raw", "cmn"], default="raw",
                    help="cmn = per-file mean removed (channel correction)")
    ap.add_argument("--max-hz", type=float, default=None,
                    help="keep only Mel bins below this frequency, e.g. 4000")
    ap.add_argument("--frames", choices=["all", "silence"], default="all",
                    help="silence = recording-setup control (silent frames only, 1 s crops)")
    args = ap.parse_args()

    # Output name encodes the input variant; default keeps the original file names
    tag = ""
    if args.features != "raw":
        tag += f"_{args.features}"
    if args.max_hz:
        tag += f"_lt{int(args.max_hz) // 1000}k"
    if args.frames != "all":
        tag += f"_{args.frames}"
    out_sum = os.path.join(RES_DIR, f"cnn_reading{tag}_summary.csv")
    out_pred = os.path.join(RES_DIR, f"cnn_reading{tag}_preds.csv")

    os.makedirs(RES_DIR, exist_ok=True)
    device = get_device()
    df = load_reading_manifest()
    folds = [args.fold] if args.fold else [1, 2, 3, 4, 5]
    specs = load_specs(df, args.features, args.max_hz, args.frames)
    n_bins = next(iter(specs.values())).shape[0]

    print(f"device: {device.type} | seeds: {args.seeds} | "
          f"max epochs: {args.epochs} | patience: {args.patience}")
    print(f"input: features={args.features} max_hz={args.max_hz} "
          f"frames={args.frames} -> {n_bins} Mel bins")

    all_m, all_p = [], []
    t0 = time.time()
    for seed in range(args.seeds):
        print(f"\n=== SEED {seed} ===")
        for k in folds:
            m, p = run_fold(k, seed, df, device, args.epochs, args.patience,
                            args.verbose, specs=specs, frames=args.frames)
            all_m.append(m)
            all_p.append(p)
            print(f"fold {k}: acc {m['acc']:.3f}  bal {m['bal_acc']:.3f}  "
                  f"f1 {m['f1']:.3f}  auc {m['auc']:.3f}  "
                  f"(n={m['n_test']}, best epoch {m['best_epoch']}, ran {m['epochs_run']})")

        s = pd.DataFrame([x for x in all_m if x["seed"] == seed])
        print(f"seed {seed} mean: acc {s.acc.mean():.3f} +/- {s.acc.std():.3f}  "
              f"bal {s.bal_acc.mean():.3f}  f1 {s.f1.mean():.3f}  "
              f"auc {s.auc.mean():.3f}")

    res = pd.DataFrame(all_m)
    preds = pd.concat(all_p, ignore_index=True)
    res.to_csv(out_sum, index=False)
    preds.to_csv(out_pred, index=False)

    print(f"\n=== CNN, READING TASK{tag} ({args.seeds} seeds x {len(folds)} folds, "
          f"{preds.groupby('seed').size().iloc[0]} test recordings) ===")
    per_seed = res.groupby("seed")[["acc", "bal_acc", "f1", "auc"]].mean()
    for col in ["acc", "bal_acc", "f1", "auc"]:
        print(f"{col:8s}: {per_seed[col].mean():.3f}  "
              f"(sd across seeds {per_seed[col].std():.3f}, "
              f"sd across folds {res.groupby('seed')[col].std().mean():.3f})")

    pooled = []
    for seed, g in preds.groupby("seed"):
        pooled.append(roc_auc_score(g["label"], g["prob"]))
    print(f"pooled out-of-fold AUC: {np.mean(pooled):.3f} "
          f"(per seed: {', '.join(f'{a:.3f}' for a in pooled)})")

    print(f"\nbaseline for reference: acc 0.848, f1 0.838, auc 0.921")
    print(f"wrote {out_sum}\n      {out_pred}")
    print(f"total time: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()