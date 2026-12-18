"""
Exp 5: pretrained comparison. Does a large pretrained speech model fall for the
same recording-setup confound as the from-scratch CNN?

Model: wav2vec2 XLS-R 300M (torchaudio WAV2VEC2_XLSR_300M), self-supervised on
436k hours in 128 languages, Italian included. Frozen: no fine-tuning.

Fixed before seeing any result:
  - layer 12 of 24 (middle layers carry the most speaker/paralinguistic
    information); a sweep over all layers is reported only as a sensitivity check
  - per-file mean + std over time of that layer's frames (2048 numbers)
  - StandardScaler + LogisticRegression(C=0.1), the openSMILE baseline's classifier
  - corpus folds, the same files as the matching CNN experiment

Arms. Each arm's audio is cut out of the recording BEFORE the model hears it, so a
"silence" embedding cannot borrow context from neighbouring speech.
  reading  raw              whole recording, as is
  reading  corrected        whole recording, per-bin log-magnitude mean removed over
                            the file (CMN on the audio, as in baseline_corrected.py),
                            then low-passed below 4 kHz (16k -> 8k -> 16k)
  reading  silence          corrected audio, silent frames only (same rule and
                            same 63 files as Exp 2b/2c)
  reading  speech_matched   corrected audio, speech frames cut to the file's
                            silence length (Exp 2c)
  interview participant     corrected audio, participant's turns (115 files, Exp 3)
  interview interviewer     corrected audio, everything outside those turns
  interview participant_matched  participant's turns cut to the interviewer length

    python ~/voice-project/src/pretrained.py            # embed (cached) + classify
"""
import os
import time

import librosa
import numpy as np
import pandas as pd
import torch
import torchaudio
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baseline_corrected import equalize
from dataset import CROP, SIL_CROP, load_reading_manifest, silence_mask
from interview_control import LOGMEL_DIR as INT_LOGMEL, load_interview_manifest
from model import get_device

ROOT = os.path.expanduser("~/voice-project")
CACHE = os.path.join(ROOT, "data", "xlsr")
RES = os.path.join(ROOT, "results")
SR, HOP = 16000, 160          # log-Mel frame = 160 samples, so masks map to audio directly
LAYER = 12                    # fixed in advance (1-based, of 24)
CHUNK = 30 * SR               # model input chunk


def correct(y):
    y = equalize(y)
    y = librosa.resample(y, orig_sr=SR, target_sr=8000)
    return librosa.resample(y, orig_sr=8000, target_sr=SR)


def frames_to_audio(y, mask):
    """Keep the audio of the log-Mel frames where mask is True, joined."""
    idx = np.repeat(mask, HOP)[: len(y)]
    return y[: len(idx)][idx]


class Embedder:
    def __init__(self, device):
        b = torchaudio.pipelines.WAV2VEC2_XLSR_300M
        assert b.sample_rate == SR
        self.model = b.get_model().to(device).eval()
        self.normalize = getattr(b, "_normalize_waveform", True)
        self.device = device

    @torch.inference_mode()
    def __call__(self, y):
        """Per-layer mean and std over time: array (24, 2, 1024)."""
        outs = []
        for s in range(0, len(y), CHUNK):
            c = y[s: s + CHUNK]
            if len(c) < SR // 2 and outs:          # tiny tail: skip
                continue
            x = torch.tensor(c, dtype=torch.float32, device=self.device)[None]
            if self.normalize:
                x = torch.nn.functional.layer_norm(x, x.shape)
            feats, _ = self.model.extract_features(x)
            outs.append(torch.stack([f[0] for f in feats]).float().cpu())  # (24, T, 1024)
        H = torch.cat(outs, dim=1)
        return torch.stack([H.mean(1), H.std(1)], dim=1).numpy()


def cached(arm, stem, fn):
    p = os.path.join(CACHE, arm, stem + ".npy")
    if os.path.exists(p):
        return np.load(p)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    e = fn()
    np.save(p, e.astype(np.float32))
    return e


def embed_all(emb):
    rows = []
    rd = load_reading_manifest()
    for i, r in rd.iterrows():
        y, _ = librosa.load(r.path16, sr=SR)
        yc = None
        sil = silence_mask(np.load(r.npy))
        n = int(sil.sum())
        get = {"reading_raw": lambda: emb(y)}
        def c():
            nonlocal yc
            if yc is None:
                yc = correct(y)
            return yc
        get["reading_corrected"] = lambda: emb(c())
        if n >= SIL_CROP:   # same 63 files as Exp 2b/2c
            get["reading_silence"] = lambda: emb(frames_to_audio(c(), sil))
            sp = np.flatnonzero(~sil)[:n]
            m = np.zeros_like(sil); m[sp] = True
            get["reading_speech_matched"] = lambda m=m: emb(frames_to_audio(c(), m))
        for arm, fn in get.items():
            rows.append(dict(arm=arm, stem=r.stem, label=r.label, fold=r.fold_id,
                             emb=cached(arm, r.stem, fn)))
        print(f"reading {i + 1}/{len(rd)}", end="\r", flush=True)
    print()

    it = load_interview_manifest()
    for i, r in it.iterrows():
        turns = np.load(os.path.join(INT_LOGMEL, r.stem + "_turns.npy"))
        other = ~turns
        if other.sum() < CROP or turns.sum() < CROP:   # same 115 files as Exp 3
            continue
        y = None
        def c():
            nonlocal y
            if y is None:
                y = correct(librosa.load(r.path16, sr=SR)[0])
            return y
        pm = np.zeros_like(turns); pm[np.flatnonzero(turns)[: int(other.sum())]] = True
        get = {"interview_participant": lambda: emb(frames_to_audio(c(), turns)),
               "interview_interviewer": lambda: emb(frames_to_audio(c(), other)),
               "interview_participant_matched": lambda: emb(frames_to_audio(c(), pm))}
        for arm, fn in get.items():
            rows.append(dict(arm=arm, stem=r.stem, label=r.label, fold=r.fold_id,
                             emb=cached(arm, r.stem, fn)))
        print(f"interview {i + 1}/{len(it)}", end="\r", flush=True)
    print()
    return pd.DataFrame(rows)


def classify(d, layer):
    """Corpus folds; returns per-file out-of-fold probabilities."""
    X = np.stack([e[layer - 1].reshape(-1) for e in d.emb])
    y, f = d.label.values, d.fold.values
    prob = np.zeros(len(d))
    for k in sorted(set(f)):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
        clf.fit(X[f != k], y[f != k])
        prob[f == k] = clf.predict_proba(X[f == k])[:, 1]
    return prob


def main():
    device = get_device()
    t0 = time.time()
    emb = Embedder(device)
    d = embed_all(emb)
    print(f"embedding done ({(time.time() - t0) / 60:.1f} min, device {device.type})")

    preds, summ = [], []
    for arm, g in d.groupby("arm", sort=False):
        g = g.reset_index(drop=True)
        p = classify(g, LAYER)
        out = g[["stem", "label", "fold"]].copy()
        out["prob"], out["arm"], out["seed"] = p, arm, 0
        preds.append(out)
        yhat = (p >= 0.5).astype(int)
        per_fold = [roc_auc_score(x.label, x.prob) for _, x in out.groupby("fold")]
        summ.append(dict(arm=arm, n=len(g), acc=accuracy_score(g.label, yhat),
                         bal_acc=balanced_accuracy_score(g.label, yhat),
                         f1=f1_score(g.label, yhat), auc=np.mean(per_fold),
                         pooled_auc=roc_auc_score(g.label, p)))
    preds = pd.concat(preds, ignore_index=True)
    summ = pd.DataFrame(summ)
    preds.to_csv(os.path.join(RES, "xlsr_preds.csv"), index=False)
    summ.to_csv(os.path.join(RES, "xlsr_summary.csv"), index=False)
    print(f"\n=== XLS-R 300M, frozen, layer {LAYER}, mean+std, LR, corpus folds ===")
    print(summ.round(3).to_string(index=False))

    wide = preds.pivot(index="stem", columns="arm", values="prob")
    for a, b in [("reading_silence", "reading_speech_matched"),
                 ("interview_participant", "interview_interviewer")]:
        print(f"corr per-file {a} vs {b}: {wide[a].corr(wide[b]):.2f}")

    print("\nsensitivity only (layer was fixed at 12 in advance): pooled AUC by layer")
    sweep = {arm: [roc_auc_score(g.label, classify(g.reset_index(drop=True), L))
                   for L in range(1, 25)] for arm, g in d.groupby("arm", sort=False)}
    sweep = pd.DataFrame(sweep, index=range(1, 25)).round(3)
    sweep.to_csv(os.path.join(RES, "xlsr_layer_sweep.csv"))
    print(sweep.to_string())
    print(f"\ntotal {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
