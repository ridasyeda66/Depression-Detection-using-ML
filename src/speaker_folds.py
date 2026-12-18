import os
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

P = os.path.expanduser("~/voice-project/data/manifest_folds.csv")
m = pd.read_csv(P)

spk = m.groupby("speaker").agg(label=("label", "first")).reset_index()

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
spk["spk_fold"] = -1
for i, (_, te) in enumerate(sgkf.split(spk, spk.label, groups=spk.speaker), start=1):
    spk.loc[te, "spk_fold"] = i

m = m.merge(spk[["speaker", "spk_fold"]], on="speaker", how="left")

print(m.groupby(["spk_fold", "label"]).speaker.nunique())
print("speakers spanning >1 spk_fold:",
      (m.groupby("speaker").spk_fold.nunique() > 1).sum())

m.to_csv(P, index=False)