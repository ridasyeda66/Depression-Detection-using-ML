import os
import librosa, soundfile as sf, pandas as pd
from tqdm import tqdm

P = os.path.expanduser("~/voice-project/data/manifest_folds.csv")
OUT = os.path.expanduser("~/voice-project/data/wav16")
m = pd.read_csv(P)

paths16 = []
for _, r in tqdm(m.iterrows(), total=len(m)):
    dest_dir = os.path.join(OUT, r.task)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, os.path.basename(r.path))
    if not os.path.exists(dest):
        y, _ = librosa.load(r.path, sr=16000, mono=True)
        sf.write(dest, y, 16000)
    paths16.append(dest)

m["path16"] = paths16
m.to_csv(P, index=False)
print("done:", len(m))