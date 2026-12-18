import os
import pandas as pd

ROOT = os.path.expanduser("~/voice-project/data/Androids-Corpus")
MAN  = os.path.expanduser("~/voice-project/data/manifest.csv")

raw = pd.read_csv(os.path.join(ROOT, "fold-lists.csv"), header=None, dtype=str)

task_row = raw.iloc[0]                      # 'Read' ... 'Interview'
fold_row = raw.iloc[1]                      # fold1 ... fold5
data     = raw.iloc[2:]

split = task_row[task_row == "Interview"].index[0]
print("Interview block starts at column:", split)

def clean(s):
    return None if pd.isna(s) else s.strip().strip("'").strip('"')

rows = []
for col in raw.columns:
    fold = clean(fold_row[col])
    if not fold or not fold.startswith("fold"):
        continue
    task = "reading" if col < split else "interview"
    for v in data[col]:
        v = clean(v)
        if v:
            rows.append(dict(stem=v, task=task, fold=int(fold[-1])))

fl = pd.DataFrame(rows)
print("\nfold rows parsed:", len(fl))
print(fl.groupby(["task", "fold"]).size())

# --- join to manifest ---
man = pd.read_csv(MAN)
man["stem"] = man["path"].str.split("/").str[-1].str.replace(".wav", "", regex=False)

m = man.merge(fl, on=["stem", "task"], how="left")
print("\nmanifest rows:", len(m))
print("rows with NO fold:", m.fold.isna().sum())
print("fold IDs not in manifest:", len(set(zip(fl.stem, fl.task)) - set(zip(man.stem, man.task))))

# --- leakage check ---
dupes = m.groupby(["stem", "task"]).size()
print("files in >1 fold:", (dupes > 1).sum())

both = m.dropna(subset=["fold"]).groupby("speaker").fold.nunique()
print("speakers spanning >1 fold:", (both > 1).sum())

m.to_csv(os.path.expanduser("~/voice-project/data/manifest_folds.csv"), index=False)

for t in ["reading", "interview"]:
    sub = m[m.task == t]
    n = sub.groupby("speaker").fold.nunique()
    print(f"{t}: speakers in >1 fold =", (n > 1).sum(), "| speakers =", len(n))