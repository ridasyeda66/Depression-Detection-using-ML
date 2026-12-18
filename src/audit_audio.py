"""
Audit the ORIGINAL audio files, before 16 kHz resampling.

Checks whether HC and PT differ in recording format or effective
bandwidth. A per-class difference in sample rate, encoding, channel
count, or spectral cutoff explains the >4 kHz noise-floor signal
as a channel artifact.

Input : data/manifest_folds.csv ('path' = original, 'path16' = resampled)
Output: results/audio_audit.csv
        figures/bandwidth_hist.png
"""
import os
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.expanduser("~/voice-project")
MANIFEST = os.path.join(ROOT, "data", "manifest_folds.csv")
RES_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "figures")

CUT_DROP_DB = 40   # cutoff = highest freq still within this of the spectral peak


def effective_bandwidth(y, sr):
    """Highest frequency with meaningful energy, from the long-term spectrum."""
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
    psd = S.mean(axis=1)
    psd_db = 10 * np.log10(psd + 1e-20)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    peak = psd_db.max()
    above = np.where(psd_db > peak - CUT_DROP_DB)[0]
    return float(freqs[above.max()]) if len(above) else 0.0


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    m = pd.read_csv(MANIFEST)
    r = m[m["task"] == "reading"].reset_index(drop=True)
    assert len(r) == 112

    rows = []
    for _, row in r.iterrows():
        p = row["path"]
        assert os.path.exists(p), f"original missing: {p}"
        info = sf.info(p)
        y, sr = librosa.load(p, sr=None, mono=True)
        rows.append({
            "stem": row["stem"],
            "label": int(row["label"]),
            "dir_group": row["dir_group"],
            "orig_sr": info.samplerate,
            "channels": info.channels,
            "fmt": info.format,
            "subtype": info.subtype,
            "dur": info.frames / info.samplerate,
            "peak_amp": float(np.abs(y).max()),
            "rms_db": float(20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-12)),
            "bandwidth": effective_bandwidth(y, sr),
        })

    d = pd.DataFrame(rows)

    print("=== ORIGINAL FORMAT x CLASS ===")
    for col in ["orig_sr", "channels", "fmt", "subtype"]:
        print(f"\n--- {col} ---")
        print(pd.crosstab(d[col], d["label"]))

    print("\n=== CONTINUOUS PROPERTIES (mean, HC vs PT) ===")
    for col in ["dur", "peak_amp", "rms_db", "bandwidth"]:
        hc, pt = d[d.label == 0][col], d[d.label == 1][col]
        print(f"{col:10s} HC {hc.mean():10.2f}   PT {pt.mean():10.2f}")

    print("\n=== effective bandwidth (Hz) distribution ===")
    print(d.groupby("label")["bandwidth"].describe()[
        ["mean", "std", "min", "25%", "50%", "75%", "max"]])

    plt.figure(figsize=(8, 4))
    for lab, name in [(0, "HC"), (1, "PT")]:
        plt.hist(d[d.label == lab]["bandwidth"], bins=25, alpha=0.6, label=name)
    plt.xlabel("effective bandwidth (Hz)")
    plt.ylabel("files")
    plt.title("Original-file bandwidth by class")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "bandwidth_hist.png"), dpi=120)

    d.to_csv(os.path.join(RES_DIR, "audio_audit.csv"), index=False)
    print("\nwrote", os.path.join(RES_DIR, "audio_audit.csv"))
    print("figure:", os.path.join(FIG_DIR, "bandwidth_hist.png"))


if __name__ == "__main__":
    main()