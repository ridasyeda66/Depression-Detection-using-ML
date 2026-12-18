import os
import pandas as pd, numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

d = pd.read_csv(os.path.expanduser("~/voice-project/data/feats_reading_smile.csv"))
meta = ["stem", "speaker", "label", "fold", "spk_fold", "gender", "age"]
X = d.drop(columns=meta).values
y = d.label.values

accs, f1s, aucs = [], [], []
for f in sorted(d.fold.unique()):
    tr, te = d.fold != f, d.fold == f
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
    clf.fit(X[tr], y[tr])
    pred = clf.predict(X[te])
    prob = clf.predict_proba(X[te])[:, 1]
    accs.append(accuracy_score(y[te], pred))
    f1s.append(f1_score(y[te], pred))
    aucs.append(roc_auc_score(y[te], prob))
    print(f"fold {f}: acc={accs[-1]:.3f} f1={f1s[-1]:.3f} auc={aucs[-1]:.3f}")

print(f"\nmean acc {np.mean(accs):.3f} +/- {np.std(accs):.3f}")
print(f"mean f1  {np.mean(f1s):.3f}")
print(f"mean auc {np.mean(aucs):.3f}")
print(f"majority baseline: {max(y.mean(), 1-y.mean()):.3f}")

# append to model_reading.py
import pandas as pd
print("\n--- confound check ---")
print(pd.crosstab(d.gender, d.label))
print(d.groupby("label").age.describe()[["mean","std"]])

from sklearn.ensemble import RandomForestClassifier
D = pd.get_dummies(d[["gender","age"]], columns=["gender"]).values
demo_acc = []
for f in sorted(d.fold.unique()):
    tr, te = d.fold != f, d.fold == f
    c = RandomForestClassifier(n_estimators=200, random_state=0).fit(D[tr], y[tr])
    demo_acc.append(accuracy_score(y[te], c.predict(D[te])))
print("demographics-only acc:", round(np.mean(demo_acc), 3))


# --- permutation test ---
from sklearn.model_selection import cross_val_score
rng = np.random.RandomState(0)

def cv_acc(labels):
    scores = []
    for f in sorted(d.fold.unique()):
        tr, te = d.fold != f, d.fold == f
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
        clf.fit(X[tr], labels[tr])
        scores.append(accuracy_score(labels[te], clf.predict(X[te])))
    return np.mean(scores)

real = cv_acc(y)
N = 200
null = []
for i in range(N):
    yp = rng.permutation(y)
    null.append(cv_acc(yp))
    if (i + 1) % 50 == 0:
        print(f"  {i+1}/{N} done")

null = np.array(null)
p = (np.sum(null >= real) + 1) / (N + 1)
print(f"\nreal acc: {real:.3f}")
print(f"null mean: {null.mean():.3f} (sd {null.std():.3f}, max {null.max():.3f})")
print(f"p-value: {p:.4f}")