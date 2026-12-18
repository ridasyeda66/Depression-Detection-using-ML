"""
Diagnose the noise-floor probe: channel artifact or pause behavior?

Input : data/logmel/reading/*.npy, data/manifest_folds.csv
Output: results/noisefloor_diagnose.csv
        figures/perbin_auc.png

Three questions:
  1. Which frequency bins carry the signal? Hum/hiss bands = channel.
     Mid bands where speech lives = probably speech leakage.
  2. Does dir_group (corpus folder structure) track the label?
  3. On VERIFIED silence only (frames 35 dB below the file's speech peak),
     does the signal survive? And does pause fraction alone predict?
"""
import os
import numpy as np
import pandas as pd
import librosa
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.expanduser("~/voice-project")
MANIFEST = os.path.join(ROOT, "data", "manifest_folds.csv")
LOGMEL_DIR = os.path.join(ROOT, "data", "logmel", "reading")
RES_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "figures")

EPS = 1e-6
SIL_DROP_DB = 35     # a frame is silence if it is this far below the speech peak
MIN_SIL_FRAMES = 100 # need >= 1 s of verified silence to use a file
HIGH_BIN_START = 48  # roughly 4 kHz and up, where speech contributes least


def cv_eval(X, y, folds, name):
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
    print(f"{name:34s} acc {np.mean(accs):.3f}  auc {np.mean(aucs):.3f}  "
          f"pooled {roc_auc_score(y, oof):.3f}")
    return oof


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    m = pd.read_csv(MANIFEST)
    r = m[m["task"] == "reading"].reset_index(drop=True)
    assert len(r) == 112

    mel_f = librosa.mel_frequencies(n_mels=64, fmin=50, fmax=8000)

    p5, sil_spec, sil_frac, ok, keep = [], [], [], [], []
    for _, row in r.iterrows():
        stem = os.path.splitext(os.path.basename(row["path16"]))[0]
        S = np.load(os.path.join(LOGMEL_DIR, stem + ".npy"))   # (64, T)

        p5.append(np.percentile(S, 5, axis=1))

        # frame loudness in dB from the linear Mel power
        mel = np.clip(np.exp(S) - EPS, 1e-12, None)
        fdb = 10.0 * np.log10(mel.sum(axis=0))
        peak = np.percentile(fdb, 95)
        sil = fdb < (peak - SIL_DROP_DB)

        sil_frac.append(sil.mean())
        if sil.sum() >= MIN_SIL_FRAMES:
            sil_spec.append(S[:, sil].mean(axis=1))
            ok.append(True)
        else:
            sil_spec.append(np.full(64, np.nan))
            ok.append(False)

        keep.append({"stem": stem, "speaker": row["speaker"],
                     "label": int(row["label"]), "fold": row["fold"],
                     "dir_group": row["dir_group"], "gender": row["gender"]})

    d = pd.DataFrame(keep)
    y = d["label"].values
    folds = d["fold"].values
    P5 = np.vstack(p5)
    SIL = np.vstack(sil_spec)
    ok = np.array(ok)
    sil_frac = np.array(sil_frac)

    # --- 1. which bins carry it -------------------------------------------
    bin_auc = np.array([roc_auc_score(y, P5[:, i]) for i in range(64)])
    dev = np.abs(bin_auc - 0.5)
    print("=== PER-BIN AUC (5th-percentile feature) ===")
    for i in np.argsort(-dev)[:10]:
        print(f"  bin {i:2d}  ~{mel_f[i]:6.0f} Hz   auc {bin_auc[i]:.3f}")
    print(f"low bins  (<300 Hz) mean |auc-0.5|: "
          f"{dev[mel_f < 300].mean():.3f}")
    print(f"mid bins (300-4k)   mean |auc-0.5|: "
          f"{dev[(mel_f >= 300) & (mel_f < 4000)].mean():.3f}")
    print(f"high bins (>4k)     mean |auc-0.5|: "
          f"{dev[mel_f >= 4000].mean():.3f}")

    plt.figure(figsize=(9, 4))
    plt.plot(mel_f, bin_auc, marker="o", ms=3)
    plt.axhline(0.5, color="k", lw=0.8)
    plt.xscale("log")
    plt.xlabel("Mel bin center (Hz)")
    plt.ylabel("univariate AUC")
    plt.title("Where the noise-floor signal lives")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "perbin_auc.png"), dpi=120)

    # --- 2. corpus folder structure ---------------------------------------
    print("\n=== dir_group x label ===")
    print(pd.crosstab(d["dir_group"], d["label"]))

    # --- 3. verified silence + pause behavior ------------------------------
    print(f"\n=== VERIFIED SILENCE (>= {MIN_SIL_FRAMES} frames) ===")
    print(f"files with enough silence: {ok.sum()} / 112  "
          f"(HC {int(((y == 0) & ok).sum())} / PT {int(((y == 1) & ok).sum())})")
    print(f"silence fraction: HC {sil_frac[y==0].mean():.3f}  "
          f"PT {sil_frac[y==1].mean():.3f}")
    print(f"pause-fraction univariate auc: {roc_auc_score(y, sil_frac):.3f} "
          f"(flip {roc_auc_score(y, -sil_frac):.3f})")

    print()
    cv_eval(P5, y, folds, "5th-pctl, all 64 bins")
    cv_eval(P5[:, HIGH_BIN_START:], y, folds, "5th-pctl, >4 kHz only")
    if ok.sum() > 60:
        cv_eval(SIL[ok], y[ok], folds[ok], "verified silence, all bins")
        cv_eval(SIL[ok][:, HIGH_BIN_START:], y[ok], folds[ok],
                "verified silence, >4 kHz only")
    else:
        print("too few files with verified silence to cross-validate")

    d["sil_frac"] = sil_frac
    d["has_silence"] = ok
    for i in range(64):
        d[f"sil_bin{i:02d}"] = SIL[:, i]
    out = os.path.join(RES_DIR, "noisefloor_diagnose.csv")
    d.to_csv(out, index=False)
    print("\nwrote", out)
    print("figure:", os.path.join(FIG_DIR, "perbin_auc.png"))


if __name__ == "__main__":
    main()