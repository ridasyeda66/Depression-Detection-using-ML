import os
import pandas as pd, numpy as np, opensmile
from tqdm import tqdm

P = os.path.expanduser("~/voice-project/data/manifest_folds.csv")
m = pd.read_csv(P)
m = m[m.task == "reading"].reset_index(drop=True)

smile = opensmile.Smile(
    feature_set=opensmile.FeatureSet.emobase,
    feature_level=opensmile.FeatureLevel.Functionals,
)

feats = []
for p in tqdm(m.path16, total=len(m)):
    feats.append(smile.process_file(p).iloc[0])

X = pd.DataFrame(feats).reset_index(drop=True)
print("feature matrix:", X.shape)

out = pd.concat([m[["stem", "speaker", "label", "fold", "spk_fold", "gender", "age"]], X], axis=1)
out.to_csv(os.path.expanduser("~/voice-project/data/feats_reading_smile.csv"), index=False)
print("saved")