import re, glob, os
import pandas as pd

ROOT = os.path.expanduser("~/voice-project/data/Androids-Corpus")
PAT = re.compile(r"^(\d{2})_([PC])([MF])(\d{2})_(\d|[xX])\.wav$")

rows = []
for task, sub in [("reading", "Reading-Task/audio"),
                  ("interview", "Interview-Task/audio")]:
    for grp in ["HC", "PT"]:
        for f in glob.glob(os.path.join(ROOT, sub, grp, "*.wav")):
            m = PAT.match(os.path.basename(f))
            if not m:
                print("UNPARSED:", os.path.basename(f)); continue
            nn, cond, gen, age, edu = m.groups()
            rows.append(dict(
                path=f, task=task, dir_group=grp,
                speaker=f"{nn}_{cond}",          # the real unique key
                label=1 if cond == "P" else 0,
                gender=gen, age=int(age),
                edu=None if edu.lower() == "x" else int(edu),
            ))

df = pd.DataFrame(rows)
df.to_csv(os.path.expanduser("~/voice-project/data/manifest.csv"), index=False)

print(df.groupby(["task", "label"]).size())
print("unique speakers:", df.speaker.nunique())
print("label vs dir mismatch:", (df.dir_group.eq("PT").astype(int) != df.label).sum())
print("speakers in both tasks:",
      df.groupby("speaker").task.nunique().eq(2).sum())