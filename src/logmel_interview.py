"""
Interview task: cache log-Mels of the FULL interview recordings and split each
into participant turns vs the gaps between them.

interview_timedata.csv gives, per file, start/end pairs of the participant's
turns (they match the audio_clip files exactly). Everything outside those
turns is the other side of the conversation, most likely the interviewer,
recorded on the same microphone in the same room. That makes it a control:
a model trained on it cannot be using the participant's voice.

No edge trimming here: the timestamps must stay aligned with the audio.
Settings otherwise identical to logmel.py.

Output: data/logmel/interview/<stem>.npy          float32 (64, T), raw log-Mel
        data/logmel/interview/<stem>_turns.npy    bool (T,), True = participant turn
        results/interview_segments.csv            per-file durations and speech fractions
"""
import os
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm

from logmel import logmel, SR, HOP
from dataset import silence_mask

ROOT = os.path.expanduser("~/voice-project")
MANIFEST = os.path.join(ROOT, "data", "manifest_folds.csv")
TIMEDATA = os.path.join(ROOT, "data", "Androids-Corpus", "interview_timedata.csv")
OUT_DIR = os.path.join(ROOT, "data", "logmel", "interview")
RES_DIR = os.path.join(ROOT, "results")


def read_turns(path):
    turns = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split(",")]
            vals = [float(p) for p in parts[1:] if p]
            assert len(vals) % 2 == 0, f"odd number of timestamps for {parts[0]}"
            pairs = list(zip(vals[0::2], vals[1::2]))
            assert all(a < b for a, b in pairs), f"bad interval in {parts[0]}"
            assert all(pairs[i][1] <= pairs[i + 1][0] for i in range(len(pairs) - 1)), \
                f"overlapping turns in {parts[0]}"
            turns[parts[0]] = pairs
    return turns


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    m = pd.read_csv(MANIFEST)
    iv = m[m["task"] == "interview"].reset_index(drop=True)
    assert len(iv) == 116
    turns = read_turns(TIMEDATA)
    assert set(turns) == set(iv["stem"]), "timedata and manifest disagree"

    rows = []
    for _, row in tqdm(iv.iterrows(), total=len(iv)):
        y, sr = librosa.load(row["path16"], sr=None, mono=True)
        assert sr == SR
        S = logmel(y)
        T = S.shape[1]
        assert np.isfinite(S).all()

        mask = np.zeros(T, dtype=bool)
        for a, b in turns[row["stem"]]:
            mask[int(round(a * SR / HOP)):int(round(b * SR / HOP))] = True
        last_end = turns[row["stem"]][-1][1]
        assert last_end <= len(y) / SR + 0.5, \
            f"{row['stem']}: turn ends at {last_end}s but audio is {len(y)/SR:.1f}s"

        np.save(os.path.join(OUT_DIR, row["stem"] + ".npy"), S)
        np.save(os.path.join(OUT_DIR, row["stem"] + "_turns.npy"), mask)

        speech = ~silence_mask(S)
        rows.append({
            "stem": row["stem"], "label": int(row["label"]), "fold": row["fold"],
            "dur": T / 100.0,
            "participant_s": mask.sum() / 100.0,
            "other_s": (~mask).sum() / 100.0,
            "speech_frac_participant": speech[mask].mean(),
            "speech_frac_other": speech[~mask].mean(),
        })

    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES_DIR, "interview_segments.csv"), index=False)
    print("\n=== INTERVIEW SEGMENTS (116 files) ===")
    print(d[["dur", "participant_s", "other_s",
             "speech_frac_participant", "speech_frac_other"]]
          .describe().loc[["mean", "min", "50%", "max"]].round(2))
    print("\nby class (mean seconds):")
    print(d.groupby("label")[["participant_s", "other_s"]].mean().round(1))
    print("\nwrote", OUT_DIR)


if __name__ == "__main__":
    main()
