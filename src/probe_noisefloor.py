"""
Confound probe: can the recording channel alone predict the label?

Input : data/logmel/reading/*.npy  (unnormalized log-Mel, 64 x T)
        data/manifest_folds.csv
Output: results/noisefloor_probe.csv  (per-file features + fold + label)
        printed per-fold accuracy / AUC

Feature = per-Mel-bin 5th percentile across time. That is roughly the
noise floor of the recording: room tone, mic self-noise, gain setting.
It contains no speech content. If a classifier reads the label off it,
the CNN result is confounded.
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = os.path.expanduser("~/voice-project")
MANIFEST = os.path.join(ROOT, "data", "manifest_folds.csv")
LOGMEL_DIR = os.path.join(ROOT, "data", "logmel", "reading")
RES_DIR = os.path.join(ROOT, "results")

PCTL = 5


def pick_fold_col(df):
    # use the same corpus-provided fold column train.py used
    prefer = ["fold", "task_fold", "corpus_fold", "fold_reading", "fold_id"]
    for c in prefer:
        if c in df.columns:
            return c
    cands = [c for c in df.columns if "fold" in c.lower()]
    assert cands, f"no fold column found in {list(df.columns)}"
    return cands[0]


def main():
    os.makedirs(RES_DIR, exist_ok=True)

    m = pd.read_csv(MANIFEST)
    r = m[m["task"] == "reading"].reset_index(drop=True)
    assert len(r) == 112, f"expected 112 reading files, got {len(r)}"

    fold_col = pick_fold_col(r)
    print("manifest columns:", list(r.columns))
    print("using fold column:", fold_col)
    print("folds:", sorted(r[fold_col].unique().tolist()))

    feats, keep = [], []
    for _, row in r.iterrows():
        stem = os.path.splitext(os.path.basename(row["path16"]))[0]
        p = os.path.join(LOGMEL_DIR, stem + ".npy")
        assert os.path.exists(p), f"missing cached log-Mel: {p}"
        S = np.load(p)                      # (64, T), unnormalized log power
        feats.append(np.percentile(S, PCTL, axis=1))   # 64 numbers
        keep.append({"stem": stem, "speaker": row["speaker"],
                     "label": int(row["label"]), "fold": row[fold_col]})

    X = np.vstack(feats).astype(np.float64)
    d = pd.DataFrame(keep)
    y = d["label"].values
    folds = d["fold"].values

    # scalar version: broadband noise floor, one number per file
    nf = X.mean(axis=1)

    accs, aucs, oof = [], [], np.zeros(len(y))
    for f in sorted(np.unique(folds)):
        te = folds == f
        tr = ~te
        # speaker leakage is impossible here (one reading file per speaker)
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, C=1.0))
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        oof[te] = p
        accs.append(accuracy_score(y[te], (p >= 0.5).astype(int)))
        aucs.append(roc_auc_score(y[te], p))
        print(f"fold {f}: n={te.sum():3d}  acc {accs[-1]:.3f}  auc {aucs[-1]:.3f}")

    maj = max((y == 0).mean(), (y == 1).mean())

    print("\n=== NOISE-FLOOR PROBE (64-bin 5th percentile, LR) ===")
    print(f"accuracy : {np.mean(accs):.3f} +/- {np.std(accs):.3f}")
    print(f"auc      : {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}")
    print(f"pooled out-of-fold auc: {roc_auc_score(y, oof):.3f}")
    print(f"majority baseline     : {maj:.3f}")

    # single-number check: does overall loudness of the silence split the classes?
    print("\n--- scalar broadband noise floor ---")
    print(f"HC mean {nf[y==0].mean():.2f}   PT mean {nf[y==1].mean():.2f}")
    print(f"univariate auc: {roc_auc_score(y, nf):.3f} "
          f"(flip: {roc_auc_score(y, -nf):.3f})")

    d["noise_floor_mean"] = nf
    d["probe_prob"] = oof
    for i in range(X.shape[1]):
        d[f"nf_bin{i:02d}"] = X[:, i]
    out = os.path.join(RES_DIR, "noisefloor_probe.csv")
    d.to_csv(out, index=False)
    print("\nwrote", out)


if __name__ == "__main__":
    main()