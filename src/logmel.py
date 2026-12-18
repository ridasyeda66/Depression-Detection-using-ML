"""
CNN arm, step 1: cache log-Mel spectrograms for the reading task.

Input : data/manifest_folds.csv (path16 column), 16 kHz wavs
Output: data/logmel/reading/<file>.npy   float32, shape (64, T)
        figures/logmel_example.png

No normalization here. Per-bin mean/std is fit on training folds only,
inside the training script, so test data never leaks into the stats.
"""
import os
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.expanduser("~/voice-project")
MANIFEST = os.path.join(ROOT, "data", "manifest_folds.csv")
OUT_DIR = os.path.join(ROOT, "data", "logmel", "reading")
FIG_DIR = os.path.join(ROOT, "figures")

# Fixed settings from the approved design
SR = 16000
N_FFT = 400         # 25 ms window
HOP = 160           # 10 ms hop
N_MELS = 64
FMIN = 50
FMAX = 8000
TRIM_DB = 40        # trims edge silence only, internal pauses are kept
EPS = 1e-6
CROP_FRAMES = 400   # 4 s crop used later; checked here so every file is long enough


def logmel(y):
    mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT,
        window="hann", center=True, power=2.0,
        n_mels=N_MELS, fmin=FMIN, fmax=FMAX,
    )
    return np.log(mel + EPS).astype(np.float32)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    m = pd.read_csv(MANIFEST)
    r = m[m["task"] == "reading"].reset_index(drop=True)
    assert len(r) == 112, f"expected 112 reading files, got {len(r)}"
    assert r["speaker"].is_unique, "reading task should have one file per speaker"

    rows = []
    for _, row in tqdm(r.iterrows(), total=len(r)):
        y, sr = librosa.load(row["path16"], sr=None, mono=True)
        assert sr == SR, f"{row['path16']} is {sr} Hz, expected {SR}"

        y_trim, _ = librosa.effects.trim(y, top_db=TRIM_DB)
        S = logmel(y_trim)

        stem = os.path.splitext(os.path.basename(row["path16"]))[0]
        np.save(os.path.join(OUT_DIR, stem + ".npy"), S)

        rows.append({
            "stem": stem,
            "speaker": row["speaker"],
            "label": int(row["label"]),
            "dur_raw": len(y) / SR,
            "dur_trim": len(y_trim) / SR,
            "n_mels": S.shape[0],
            "frames": S.shape[1],
            "vmin": float(S.min()),
            "vmax": float(S.max()),
            "n_bad": int((~np.isfinite(S)).sum()),
        })

    s = pd.DataFrame(rows)
    trimmed = s["dur_raw"] - s["dur_trim"]
    short = s[s["frames"] < CROP_FRAMES]

    print("\n=== LOG-MEL SANITY CHECK ===")
    print("files saved:", len(s), "->", OUT_DIR)
    print("labels: HC =", int((s.label == 0).sum()), "| PT =", int((s.label == 1).sum()))
    print("n_mels unique:", sorted(s["n_mels"].unique().tolist()))
    print(f"frames: min {s.frames.min()}  median {int(s.frames.median())}  max {s.frames.max()}")
    print(f"trimmed seconds per file: mean {trimmed.mean():.2f}  max {trimmed.max():.2f}")
    print(f"log-Mel values: min {s.vmin.min():.2f}  max {s.vmax.max():.2f}")
    print("non-finite values:", int(s.n_bad.sum()))
    print(f"files shorter than {CROP_FRAMES} frames:", len(short))

    assert (s["n_mels"] == N_MELS).all(), "wrong number of Mel bins"
    assert s["n_bad"].sum() == 0, "NaN or inf found in spectrograms"
    assert len(short) == 0, "some files are shorter than one 4 s crop"

    # Example figure: first 10 s of one HC and one PT file
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, lab, name in zip(axes, [0, 1], ["HC", "PT"]):
        stem = s[s.label == lab]["stem"].iloc[0]
        S = np.load(os.path.join(OUT_DIR, stem + ".npy"))[:, :1000]
        im = ax.imshow(
            S, origin="lower", aspect="auto", cmap="magma",
            extent=[0, S.shape[1] * HOP / SR, 0, N_MELS],
        )
        ax.set_title(f"{name}: {stem}")
        ax.set_ylabel("Mel bin")
        fig.colorbar(im, ax=ax, label="log power")
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    out_png = os.path.join(FIG_DIR, "logmel_example.png")
    fig.savefig(out_png, dpi=120)
    print("example plot:", out_png)


if __name__ == "__main__":
    main()