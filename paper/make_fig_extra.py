"""Figs. 2-4 of the paper, computed from the data and saved results.

Fig. 2 spectrograms.pdf : log-Mel of one HC and one PT reading file (first 12 s),
                          shared colour scale, silent frames marked
Fig. 3 noise_floor.pdf  : per-band 5th-percentile log-Mel energy, mean per group,
                          raw reading files (what the noise-floor probe sees)
Fig. 4 xlsr_vs_cnn.pdf  : pooled AUC of XLS-R 300M (frozen) vs the CNN, same inputs

    cd ~/voice-project/paper && python make_fig_extra.py
"""
import os
import sys

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.expanduser("~/voice-project")
sys.path.insert(0, os.path.join(ROOT, "src"))
from dataset import EPS, FMAX, FMIN, N_MELS, load_reading_manifest, silence_mask  # noqa: E402

RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper", "figures")
plt.rcParams.update({"font.family": "serif", "font.size": 8})
F = librosa.mel_frequencies(n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
TICKS = [0, 16, 32, 48, 63]
hz = lambda v: f"{v / 1000:.1f}k" if v >= 1000 else f"{int(v)}"
to_db = lambda S: 10 * np.log10(np.clip(np.exp(S.astype(np.float64)) - EPS, 1e-12, None))

df = load_reading_manifest()

# ---- Fig. 2: example spectrograms (median-silence examples chosen in the report)
ex = [("Healthy control", "05_CF41_3"), ("Patient", "01_PM58_2")]
dbs, masks = [], []
for _, stem in ex:
    S = np.load(df.loc[df.stem == stem, "npy"].item())
    dbs.append(to_db(S[:, :1200]))
    masks.append(silence_mask(S)[:1200])
allv = np.concatenate([d.ravel() for d in dbs])
vmin, vmax = np.percentile(allv, 2), np.percentile(allv, 99.5)
fig, axs = plt.subplots(2, 1, figsize=(7.0, 3.6), sharex=True, constrained_layout=True)
for ax, (name, _), d, m in zip(axs, ex, dbs, masks):
    im = ax.imshow(d, origin="lower", aspect="auto", cmap="magma",
                   extent=[0, 12, 0, N_MELS], vmin=vmin, vmax=vmax)
    ax.imshow(m[None, :].astype(float), origin="lower", aspect="auto",
              extent=[0, 12, N_MELS + 0.5, N_MELS + 4], vmin=0, vmax=1,
              cmap=matplotlib.colors.ListedColormap(["white", "#1f9bff"]))
    ax.set_ylim(0, N_MELS + 4)
    ax.set_yticks(TICKS); ax.set_yticklabels([hz(F[i]) for i in TICKS]); ax.set_ylabel("Hz")
    ax.axhline(49, color="white", ls="--", lw=0.6)
    ax.set_title(f"{name}: silent frames {m.mean() * 100:.0f}% (blue strip); "
                 f"median level in silence {np.median(d[:, m]):.0f} dB", loc="left", fontsize=8)
axs[1].set_xlabel("Time (s), first 12 s of the reading task")
fig.colorbar(im, ax=axs, label="dB (shared scale)", shrink=0.85)
fig.savefig(os.path.join(OUT, "spectrograms.pdf"))
fig.savefig("/private/tmp/claude-501/s/653311032102/scratchpad/spectrograms_v2.png", dpi=160)
plt.close(fig)

# ---- Fig. 3: noise floor per band, by group
nf = {0: [], 1: []}
for p, lab in zip(df.npy, df.label):
    nf[lab].append(np.percentile(to_db(np.load(p)), 5, axis=1))
hc, pt = np.mean(nf[0], 0), np.mean(nf[1], 0)
fig, ax = plt.subplots(figsize=(3.4, 2.2))
x = np.arange(N_MELS)
ax.plot(x, hc, color="#1f6fd1", lw=1.4, label=f"Healthy controls (n={len(nf[0])})")
ax.plot(x, pt, color="#8a8a8a", lw=1.4, label=f"Patients (n={len(nf[1])})")
ax.set_xticks(TICKS); ax.set_xticklabels([hz(F[i]) for i in TICKS])
ax.set_xlabel("Frequency (Hz, Mel-spaced bands)"); ax.set_ylabel("Noise floor (dB)")
ax.legend(frameon=False, fontsize=7)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "noise_floor.pdf"))
plt.close(fig)
gap = hc[:-1] - pt[:-1]
print(f"noise floor HC - PT: min {gap.min():.1f}, max {gap.max():.1f} dB")

# ---- Fig. 4: XLS-R vs CNN, pooled AUC from saved predictions
def pooled(p):
    return np.mean([roc_auc_score(g.label, g.prob) for _, g in p.groupby("seed")])

rd = lambda f: pd.read_csv(os.path.join(RES, f))
xl, mt, ic = rd("xlsr_preds.csv"), rd("cnn_reading_matched_preds.csv"), rd("cnn_interview_control_preds.csv")
rows = [
    ("Reading, raw", xl[xl.arm == "reading_raw"], rd("cnn_reading_preds.csv")),
    ("Reading, corrected", xl[xl.arm == "reading_corrected"], rd("cnn_reading_cmn_lt4k_preds.csv")),
    ("Reading, silence only", xl[xl.arm == "reading_silence"], rd("cnn_reading_cmn_lt4k_silence_preds.csv")),
    ("Reading, speech, equal length", xl[xl.arm == "reading_speech_matched"], mt[mt.arm == "speech_matched"]),
    ("Interview, participant", xl[xl.arm == "interview_participant"], ic[ic.arm == "participant"]),
    ("Interview, interviewer side", xl[xl.arm == "interview_interviewer"], ic[ic.arm == "interviewer"]),
]
fig, ax = plt.subplots(figsize=(3.4, 2.6))
y = np.arange(len(rows))[::-1]
for yi, (lab, a, b) in zip(y, rows):
    for off, p, c in ((0.19, a, "#1f6fd1"), (-0.19, b, "#9a9a9a")):
        v = pooled(p)
        ax.barh(yi + off, v, height=0.36, color=c)
        ax.text(v + 0.01, yi + off, f"{v:.3f}", va="center", fontsize=6.5)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
ax.axvline(0.5, color="black", lw=0.6, ls="--")
ax.set_xlim(0, 1.18); ax.set_xticks([0, 0.5, 1.0]); ax.set_xlabel("Pooled AUC (dashed: chance)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#1f6fd1", label="XLS-R 300M (frozen)"),
                   Patch(color="#9a9a9a", label="CNN from scratch")],
          frameon=False, fontsize=6.5, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "xlsr_vs_cnn.pdf"), bbox_inches="tight", pad_inches=0.02)
print("wrote spectrograms.pdf, noise_floor.pdf, xlsr_vs_cnn.pdf")
