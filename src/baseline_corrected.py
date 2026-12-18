"""
Exp 1b: openSMILE + logistic regression baseline on channel-corrected audio.

The CNN's correction (CMN on log-Mel + bins < 4 kHz) cannot be applied to
openSMILE functionals directly, so the same correction is applied to the AUDIO,
then features are re-extracted:

  raw      original 16 kHz audio (reproduces Exp 1; predictions now saved)
  lt4k     low-passed: resampled to 8 kHz, so nothing above 4 kHz is left
  cmn_lt4k per-file spectral equalization (the audio equivalent of CMN: each
           STFT frequency bin's mean log-magnitude over the file is removed,
           original phase kept, inverse STFT), then low-passed as above

Model, folds and settings are identical to Exp 1 (model_reading.py):
StandardScaler + LogisticRegression(C=0.1, max_iter=2000), corpus reading folds.

    python ~/voice-project/src/baseline_corrected.py
"""
import os

import librosa
import numpy as np
import opensmile
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.expanduser("~/voice-project")
MANIFEST = os.path.join(ROOT, "data", "manifest_folds.csv")
CACHE = os.path.join(ROOT, "data", "feats_reading_smile_{}.csv")
RES = os.path.join(ROOT, "results")
SR = 16000
N_FFT, HOP = 400, 160     # same framing as the log-Mel cache


def equalize(y):
    """Remove each frequency bin's mean log-magnitude over the file (CMN on the audio)."""
    S = librosa.stft(y, n_fft=N_FFT, hop_length=HOP)
    mag, phase = np.abs(S), np.angle(S)
    logm = np.log(mag + 1e-8)
    logm -= logm.mean(axis=1, keepdims=True)
    y2 = librosa.istft(np.exp(logm) * np.exp(1j * phase), hop_length=HOP, length=len(y))
    return y2 / (np.max(np.abs(y2)) + 1e-9) * 0.5   # fixed peak, avoids clipping


def features(m, variant, smile):
    path = CACHE.format(variant)
    if os.path.exists(path):
        return pd.read_csv(path)
    rows = []
    for p in m.path16:
        y, _ = librosa.load(p, sr=SR)
        if variant == "cmn_lt4k":
            y = equalize(y)
        if variant in ("lt4k", "cmn_lt4k"):
            y, sr = librosa.resample(y, orig_sr=SR, target_sr=8000), 8000
        else:
            sr = SR
        rows.append(smile.process_signal(y, sr).iloc[0])
    X = pd.DataFrame(rows).reset_index(drop=True)
    out = pd.concat([m[["stem", "speaker", "label", "fold"]].reset_index(drop=True), X], axis=1)
    out.to_csv(path, index=False)
    return out


def main():
    m = pd.read_csv(MANIFEST)
    m = m[m.task == "reading"].reset_index(drop=True)
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.emobase,
                            feature_level=opensmile.FeatureLevel.Functionals)
    summ, preds = [], []
    for variant in ["raw", "lt4k", "cmn_lt4k"]:
        d = features(m, variant, smile)
        X = d.drop(columns=["stem", "speaker", "label", "fold"]).values
        X = np.nan_to_num(X)
        y = d.label.values
        for f in sorted(d.fold.unique()):
            tr, te = (d.fold != f).values, (d.fold == f).values
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
            clf.fit(X[tr], y[tr])
            prob = clf.predict_proba(X[te])[:, 1]
            pred = (prob >= 0.5).astype(int)
            summ.append(dict(variant=variant, fold=f, acc=accuracy_score(y[te], pred),
                             f1=f1_score(y[te], pred), auc=roc_auc_score(y[te], prob)))
            preds.append(pd.DataFrame(dict(variant=variant, seed=0, fold=f,
                                           stem=d.stem[te], speaker=d.speaker[te],
                                           label=y[te], prob=prob)))
    s = pd.DataFrame(summ)
    p = pd.concat(preds, ignore_index=True)
    s.to_csv(os.path.join(RES, "baseline_corrected_summary.csv"), index=False)
    p.to_csv(os.path.join(RES, "baseline_corrected_preds.csv"), index=False)

    print("=== openSMILE emobase + LR, reading task, corpus folds ===")
    print(f"{'variant':10s} {'acc':>6s} {'sd':>6s} {'f1':>6s} {'auc':>6s} {'pooled':>7s}")
    for v, g in s.groupby("variant", sort=False):
        pp = p[p.variant == v]
        print(f"{v:10s} {g.acc.mean():6.3f} {g.acc.std(ddof=0):6.3f} {g.f1.mean():6.3f} "
              f"{g.auc.mean():6.3f} {roc_auc_score(pp.label, pp.prob):7.3f}")
    print("Exp 1 reference (raw): acc 0.848 +/- 0.060, f1 0.838, auc 0.921")


if __name__ == "__main__":
    main()
