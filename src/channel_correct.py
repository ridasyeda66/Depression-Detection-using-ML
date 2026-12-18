"""
Channel correction + re-probe.

Builds normalized copies of the cached log-Mels and re-runs the
noise-floor probe on each. The probe must fall to ~0.5 before the
CNN numbers mean anything.

Variants:
  raw    : as cached (reference, should reproduce 0.759 / 0.876)
  cmn    : per-file per-bin mean subtracted (removes a static filter)
  cmvn   : cmn + per-bin variance normalization
  *_lo   : same but bins below 4 kHz only

Output: data/logmel_cmn/reading/, data/logmel_cmvn/reading/
        results/channel_correction.csv
"""
import os
import numpy as np
import pandas as pd
import librosa
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = os.path.expanduser("~/voice-project")
MANIFEST = os.path.join(ROOT, "data", "manifest_folds.csv")
SRC_DIR = os.path.join(ROOT, "data", "logmel", "reading")
RES_DIR = os.path.join(ROOT, "results")
OUT = {"cmn": os.path.join(ROOT, "data", "logmel_cmn", "reading"),
       "cmvn": os.path.join(ROOT, "data", "logmel_cmvn", "reading")}

FMIN, FMAX, N_MELS = 50, 8000, 64
LO_MAX_HZ = 4000
EPS = 1e-6
SIL_DROP_DB = 35


def probe(X, y, folds, name, rows):
    accs, aucs, oof = [], [], np.zeros(len(y))
    for f in sorted(np.unique(folds)):
        te = folds == f
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, C=1.0))
        clf.fit(X[~te], y[~te])
        p = clf.predict_proba(X[te])[:, 1]
        oof[te] = p
        accs.append(accuracy_score(y[te], (p >= 0.5).astype(int)))
        aucs.append(roc_auc_score(y[te], p))
    pooled = roc_auc_score(y, oof)
    flag = "CLEAN" if pooled < 0.62 else ("partial" if pooled < 0.75 else "CONFOUNDED")
    print(f"{name:28s} acc {np.mean(accs):.3f}  auc {np.mean(aucs):.3f}  "
          f"pooled {pooled:.3f}   {flag}")
    rows.append({"variant": name, "acc": np.mean(accs),
                 "auc": np.mean(aucs), "pooled_auc": pooled})


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    for d in OUT.values():
        os.makedirs(d, exist_ok=True)

    mel_f = librosa.mel_frequencies(n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    lo = mel_f < LO_MAX_HZ
    print(f"bins below {LO_MAX_HZ} Hz: {lo.sum()} of {N_MELS}")

    m = pd.read_csv(MANIFEST)
    r = m[m["task"] == "reading"].reset_index(drop=True)
    assert len(r) == 112

    feat = {k: [] for k in ["raw", "cmn", "cmvn"]}
    sil_feat = {k: [] for k in ["raw", "cmn", "cmvn"]}
    ok, keep = [], []

    for _, row in r.iterrows():
        stem = row["stem"]
        S = np.load(os.path.join(SRC_DIR, stem + ".npy"))      # (64, T)

        mu = S.mean(axis=1, keepdims=True)
        sd = S.std(axis=1, keepdims=True) + 1e-8
        variants = {"raw": S, "cmn": S - mu, "cmvn": (S - mu) / sd}

        for k in ("cmn", "cmvn"):
            np.save(os.path.join(OUT[k], stem + ".npy"),
                    variants[k].astype(np.float32))

        # silence mask from the RAW spectrogram, same definition as before
        mel = np.clip(np.exp(S) - EPS, 1e-12, None)
        fdb = 10 * np.log10(mel.sum(axis=0))
        sil = fdb < (np.percentile(fdb, 95) - SIL_DROP_DB)
        enough = sil.sum() >= 100
        ok.append(enough)

        for k, V in variants.items():
            feat[k].append(np.percentile(V, 5, axis=1))
            sil_feat[k].append(V[:, sil].mean(axis=1) if enough
                               else np.full(N_MELS, np.nan))

        keep.append({"stem": stem, "label": int(row["label"]),
                     "fold": row["fold"]})

    d = pd.DataFrame(keep)
    y = d["label"].values
    folds = d["fold"].values
    ok = np.array(ok)
    rows = []

    print("\n=== NOISE-FLOOR PROBE, 5th percentile ===")
    for k in ("raw", "cmn", "cmvn"):
        X = np.vstack(feat[k])
        probe(X, y, folds, f"{k}, all bins", rows)
        probe(X[:, lo], y, folds, f"{k}, <4 kHz", rows)

    print(f"\n=== VERIFIED SILENCE ({ok.sum()} files) ===")
    for k in ("raw", "cmn", "cmvn"):
        X = np.vstack(sil_feat[k])[ok]
        probe(X, y[ok], folds[ok], f"{k}, silence all bins", rows)
        probe(X[:, lo], y[ok], folds[ok], f"{k}, silence <4 kHz", rows)

    pd.DataFrame(rows).to_csv(
        os.path.join(RES_DIR, "channel_correction.csv"), index=False)
    print("\nwrote", os.path.join(RES_DIR, "channel_correction.csv"))
    print("cached:", OUT["cmn"], "and", OUT["cmvn"])


if __name__ == "__main__":
    main()