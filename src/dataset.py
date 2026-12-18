"""
CNN arm, step 2: fold splits, training-fold normalization, crop and window datasets.
Reading task only. No model code here.

Self-test:
    python ~/voice-project/src/dataset.py
"""
import os
import re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

ROOT = os.path.expanduser("~/voice-project")
MANIFEST = os.path.join(ROOT, "data", "manifest_folds.csv")
LOGMEL_DIR = os.path.join(ROOT, "data", "logmel", "reading")

# Fixed settings from the approved design
CROP = 400             # 4 s at 10 ms hop
EVAL_HOP = 200         # 2 s hop for eval windows
CROPS_PER_REC = 8      # random training crops per recording per epoch
VAL_FRAC = 0.2         # inner validation split for early stopping
SPLIT_SEED = 42        # fixed inner split, independent of training seed
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64

GAIN_DB = 6.0
N_FREQ_MASKS, FREQ_MASK_MAX = 2, 8
N_TIME_MASKS, TIME_MASK_MAX = 2, 40   # for a 400-frame crop; scaled for shorter crops
DB_TO_LOG = np.log(10.0) / 10.0   # +g dB in power = +g*ln(10)/10 in natural-log power

# Channel-correction options (added after the noise-floor probe, Sep 20).
# Defaults reproduce the original run exactly.
N_MELS, FMIN, FMAX = 64, 50, 8000   # must match logmel.py
EPS = 1e-6                          # log floor used in logmel.py
SIL_DROP_DB = 35                    # silence = frame >= 35 dB below the file's 95th-pct frame level
SIL_CROP = 100                      # 1 s crops for the silence-only control
SIL_HOP = 50


# ---------------------------------------------------------------- manifest

def parse_fold(v):
    m = re.search(r"\d+", str(v))
    if m is None:
        raise ValueError(f"cannot parse fold value: {v!r}")
    return int(m.group())


def load_reading_manifest():
    m = pd.read_csv(MANIFEST)
    r = m[m["task"] == "reading"].copy().reset_index(drop=True)
    assert len(r) == 112, f"expected 112 reading files, got {len(r)}"
    assert r["fold"].notna().all(), "some reading files have no corpus fold"
    assert r["speaker"].is_unique, "reading task should have one file per speaker"

    r["fold_id"] = r["fold"].apply(parse_fold)
    assert set(r["fold_id"]) == {1, 2, 3, 4, 5}, f"unexpected folds: {sorted(set(r['fold_id']))}"

    r["stem"] = r["path16"].apply(lambda p: os.path.splitext(os.path.basename(p))[0])
    r["npy"] = r["stem"].apply(lambda s: os.path.join(LOGMEL_DIR, s + ".npy"))
    missing = [p for p in r["npy"] if not os.path.exists(p)]
    assert not missing, f"{len(missing)} log-Mel files missing, rerun logmel.py"

    r["label"] = r["label"].astype(int)
    return r


# ---------------------------------------------------------------- splits

def check_no_leakage(train, val, test):
    s_tr, s_va, s_te = set(train["speaker"]), set(val["speaker"]), set(test["speaker"])
    assert not (s_tr & s_va), f"speaker leak train/val: {s_tr & s_va}"
    assert not (s_tr & s_te), f"speaker leak train/test: {s_tr & s_te}"
    assert not (s_va & s_te), f"speaker leak val/test: {s_va & s_te}"


def make_split(df, test_fold, val_frac=VAL_FRAC, seed=SPLIT_SEED):
    """Test = corpus fold. Val = stratified 20% of the remaining speakers."""
    test = df[df["fold_id"] == test_fold]
    rest = df[df["fold_id"] != test_fold]
    tr_idx, va_idx = train_test_split(
        rest.index, test_size=val_frac, stratify=rest["label"], random_state=seed
    )
    train, val = rest.loc[tr_idx], rest.loc[va_idx]
    check_no_leakage(train, val, test)
    assert len(train) + len(val) + len(test) == len(df)
    return (train.reset_index(drop=True),
            val.reset_index(drop=True),
            test.reset_index(drop=True))


# ---------------------------------------------------------------- normalization

def fit_norm(specs, stems):
    """Per-Mel-bin mean/std over all frames of the given (training) files only."""
    s1 = s2 = None
    n = 0
    for st in stems:
        S = specs[st].astype(np.float64)
        if s1 is None:
            s1 = np.zeros(S.shape[0])
            s2 = np.zeros(S.shape[0])
        s1 += S.sum(axis=1)
        s2 += (S ** 2).sum(axis=1)
        n += S.shape[1]
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0))
    return mean.astype(np.float32), np.maximum(std, 1e-5).astype(np.float32)


# ---------------------------------------------------------------- input variants

def silence_mask(S_raw):
    """Frames >= SIL_DROP_DB below the file's speech level. Same rule as
    diagnose_noisefloor.py / channel_correct.py. Uses the RAW log-Mel."""
    mel = np.clip(np.exp(S_raw.astype(np.float64)) - EPS, 1e-12, None)
    fdb = 10.0 * np.log10(mel.sum(axis=0))
    return fdb < (np.percentile(fdb, 95) - SIL_DROP_DB)


def load_specs(df, features="raw", max_hz=None, frames="all"):
    """Load cached log-Mels and apply the input variant.

    features: "raw" (as cached) or "cmn" (per-file, per-bin mean over the whole
              recording subtracted: removes a fixed microphone/room filter)
    max_hz  : keep only Mel bins centred below this frequency (None = all 64)
    frames  : "all" (keep pauses, the main setting) or "silence" (only the
              silent frames, joined together: the recording-setup control)
    """
    assert features in ("raw", "cmn"), features
    assert frames in ("all", "silence"), frames
    keep = np.ones(N_MELS, dtype=bool)
    if max_hz is not None:
        import librosa
        keep = librosa.mel_frequencies(n_mels=N_MELS, fmin=FMIN, fmax=FMAX) < max_hz

    specs = {}
    for stem, p in zip(df["stem"], df["npy"]):
        S = np.load(p)
        V = S - S.mean(axis=1, keepdims=True) if features == "cmn" else S
        if frames == "silence":
            V = V[:, silence_mask(S)]
        specs[stem] = np.ascontiguousarray(V[keep], dtype=np.float32)
    return specs


# ---------------------------------------------------------------- augmentation

def spec_augment(x):
    """x: normalized (F, T) tensor. Masks set to 0 = training mean."""
    F, T = x.shape
    t_max = max(1, TIME_MASK_MAX * T // CROP)   # 40 frames for 4 s, 10 for 1 s
    for _ in range(N_FREQ_MASKS):
        w = int(torch.randint(0, FREQ_MASK_MAX + 1, (1,)))
        f0 = int(torch.randint(0, F - w + 1, (1,)))
        x[f0:f0 + w, :] = 0.0
    for _ in range(N_TIME_MASKS):
        w = int(torch.randint(0, t_max + 1, (1,)))
        t0 = int(torch.randint(0, T - w + 1, (1,)))
        x[:, t0:t0 + w] = 0.0
    return x


# ---------------------------------------------------------------- datasets

class TrainCrops(Dataset):
    """CROPS_PER_REC random 4 s crops per recording per epoch.
    Order: crop -> random gain -> normalize -> SpecAugment."""

    def __init__(self, df, specs, mean, std, crops_per_rec=CROPS_PER_REC, augment=True,
                 crop=CROP):
        self.stems = df["stem"].tolist()
        self.labels = df["label"].tolist()
        self.specs = specs
        self.mean = torch.from_numpy(mean)[:, None]
        self.std = torch.from_numpy(std)[:, None]
        self.k = crops_per_rec
        self.augment = augment
        self.crop = crop

    def __len__(self):
        return len(self.stems) * self.k

    def __getitem__(self, i):
        r = i // self.k
        S = self.specs[self.stems[r]]
        s = int(torch.randint(0, S.shape[1] - self.crop + 1, (1,)))
        x = torch.from_numpy(S[:, s:s + self.crop].copy())
        if self.augment:
            g = (torch.rand(1).item() * 2.0 - 1.0) * GAIN_DB
            x = x + g * DB_TO_LOG
        x = (x - self.mean) / self.std
        if self.augment:
            x = spec_augment(x)
        return x.unsqueeze(0), torch.tensor(float(self.labels[r])), r


class EvalWindows(Dataset):
    """Sliding 4 s windows, 2 s hop, plus one window flush with the end.
    Returns the recording index so predictions can be averaged per recording."""

    def __init__(self, df, specs, mean, std, hop=EVAL_HOP, crop=CROP):
        self.stems = df["stem"].tolist()
        self.labels = df["label"].tolist()
        self.specs = specs
        self.mean = torch.from_numpy(mean)[:, None]
        self.std = torch.from_numpy(std)[:, None]
        self.crop = crop
        self.index = []
        for r, st in enumerate(self.stems):
            T = specs[st].shape[1]
            starts = list(range(0, T - crop + 1, hop))
            if starts[-1] != T - crop:
                starts.append(T - crop)
            self.index += [(r, s) for s in starts]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        r, s = self.index[i]
        x = torch.from_numpy(self.specs[self.stems[r]][:, s:s + self.crop].copy())
        x = (x - self.mean) / self.std
        return x.unsqueeze(0), torch.tensor(float(self.labels[r])), r


# ---------------------------------------------------------------- per-fold bundle

def make_fold_data(test_fold, df=None, batch_size=BATCH_SIZE,
                   features="raw", max_hz=None, frames="all", specs=None):
    """Split first (same speakers per fold for every variant), then build loaders.
    For frames="silence", files with less than SIL_CROP silent frames are dropped
    from train, val and test AFTER the split, so no speaker changes side."""
    if df is None:
        df = load_reading_manifest()
    train, val, test = make_split(df, test_fold)

    if specs is None:
        specs = load_specs(df, features, max_hz, frames)
    crop = SIL_CROP if frames == "silence" else CROP
    hop = SIL_HOP if frames == "silence" else EVAL_HOP

    def usable(d):
        return d[[specs[s].shape[1] >= crop for s in d["stem"]]].reset_index(drop=True)

    n_before = len(train) + len(val) + len(test)
    train, val, test = usable(train), usable(val), usable(test)
    check_no_leakage(train, val, test)
    for name, d in (("train", train), ("val", val), ("test", test)):
        assert d["label"].nunique() == 2, f"fold {test_fold} {name} lost a class"

    d = build_loaders(train, val, test, specs, crop, hop, batch_size)
    d["n_dropped"] = n_before - (len(train) + len(val) + len(test))
    return d


def build_loaders(train, val, test, specs, crop=CROP, hop=EVAL_HOP, batch_size=BATCH_SIZE):
    """Normalization stats from training stems only, then the three loaders."""
    check_no_leakage(train, val, test)
    mean, std = fit_norm(specs, train["stem"])

    n_pos = int(train["label"].sum())
    n_neg = len(train) - n_pos

    return {
        "train_df": train,
        "val_df": val,
        "test_df": test,
        "crop": crop,
        "mean": mean,
        "std": std,
        "pos_weight": n_neg / n_pos,
        "train_loader": DataLoader(
            TrainCrops(train, specs, mean, std, crop=crop),
            batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0,
        ),
        "val_loader": DataLoader(
            EvalWindows(val, specs, mean, std, hop=hop, crop=crop),
            batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=0,
        ),
        "test_loader": DataLoader(
            EvalWindows(test, specs, mean, std, hop=hop, crop=crop),
            batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=0,
        ),
    }


# ---------------------------------------------------------------- self-test

def _counts(d):
    hc = int((d["label"] == 0).sum())
    pt = int((d["label"] == 1).sum())
    return f"{len(d):3d} (HC {hc:2d} / PT {pt:2d})"


if __name__ == "__main__":
    torch.manual_seed(0)
    df = load_reading_manifest()
    print("raw fold values in manifest:", sorted(df["fold"].astype(str).unique()))

    print("\n=== SPLITS (leakage asserts run for every fold) ===")
    for k in range(1, 6):
        tr, va, te = make_split(df, k)
        print(f"fold {k}: train {_counts(tr)} | val {_counts(va)} | test {_counts(te)}")

    print("\n=== FOLD 1 LOADERS ===")
    d = make_fold_data(1, df)
    print("normalization fit on", len(d["train_df"]), "training files only")
    print(f"pos_weight: {d['pos_weight']:.3f}")

    for name in ["train_loader", "val_loader", "test_loader"]:
        dl = d[name]
        x, y, r = next(iter(dl))
        print(f"{name}: {len(dl.dataset)} items, {len(dl)} batches, "
              f"x {tuple(x.shape)}, y {tuple(y.shape)}, "
              f"mean {x.mean().item():.2f}, std {x.std().item():.2f}")

    w = d["test_loader"].dataset
    per_rec = pd.Series([r for r, _ in w.index]).value_counts()
    print(f"test windows per recording: min {per_rec.min()}  max {per_rec.max()}")

    print("\n=== CHANNEL-CORRECTION VARIANTS (fold 1) ===")
    for kw in [dict(features="cmn", max_hz=4000, frames="all"),
               dict(features="cmn", max_hz=4000, frames="silence")]:
        d = make_fold_data(1, df, **kw)
        x, _, _ = next(iter(d["train_loader"]))
        print(f"{kw}: x {tuple(x.shape)} | train {len(d['train_df'])} "
              f"val {len(d['val_df'])} test {len(d['test_df'])} "
              f"| dropped {d['n_dropped']} | test windows {len(d['test_loader'].dataset)}")

    print("\nall checks passed")