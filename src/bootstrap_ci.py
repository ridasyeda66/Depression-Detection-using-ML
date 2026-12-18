"""
Bootstrap 95% confidence intervals for pooled AUC, from saved out-of-fold predictions.
No retraining.

Unit of resampling = recording (one per speaker per task), stratified by class
(HC and PT resampled separately, so every resample has both). 2000 resamples.
Each resample uses the same recordings for every seed; the statistic is the pooled
AUC per seed, averaged over seeds (the "pooled AUC" reported in results.md).

  CI        2.5th-97.5th percentile of the bootstrap distribution
  p(<=0.5)  share of resamples with AUC <= 0.5 (one-sided test against chance)
Paired comparisons resample the SAME recordings for both models (only recordings
present in both), and report the CI of the AUC difference.

    python ~/voice-project/src/bootstrap_ci.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = os.path.expanduser("~/voice-project")
RES = os.path.join(ROOT, "results")
N_BOOT = 2000
SEED = 42   # each test gets its own generator from this seed, so adding a test never changes another's CI


def auc(y, p):
    """Mann-Whitney AUC (ties count half), same as sklearn's roc_auc_score."""
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def table(df):
    """stems x seeds probability matrix + label vector."""
    w = df.pivot_table(index="stem", columns="seed", values="prob")
    lab = df.groupby("stem").label.first().reindex(w.index).values.astype(int)
    return w, lab


def boot_idx(lab):
    rng = np.random.default_rng(SEED)
    i0, i1 = np.where(lab == 0)[0], np.where(lab == 1)[0]
    for _ in range(N_BOOT):
        yield np.concatenate([rng.choice(i0, len(i0)), rng.choice(i1, len(i1))])


def stat(P, y, idx):
    return np.mean([auc(y[idx], P[idx, s]) for s in range(P.shape[1])])


def single(df):
    w, y = table(df)
    P = w.values
    full = stat(P, y, np.arange(len(y)))
    b = np.array([stat(P, y, i) for i in boot_idx(y)])
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(n=len(y), auc=full, lo=lo, hi=hi, p_chance=(b <= 0.5).mean())


def paired(da, db):
    wa, ya = table(da)
    wb, _ = table(db)
    common = wa.index.intersection(wb.index)
    wa, wb = wa.loc[common], wb.loc[common]
    y = da.groupby("stem").label.first().reindex(common).values.astype(int)
    A, B = wa.values, wb.values
    full = stat(A, y, np.arange(len(y))) - stat(B, y, np.arange(len(y)))
    b = np.array([stat(A, y, i) - stat(B, y, i) for i in boot_idx(y)])
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(n=len(y), diff=full, lo=lo, hi=hi, p_le0=(b <= 0).mean())


def main():
    rd = lambda f: pd.read_csv(os.path.join(RES, f))
    base = rd("baseline_corrected_preds.csv")
    nf = rd("noisefloor_probe.csv").rename(columns={"probe_prob": "prob"}).assign(seed=0)
    ic = rd("cnn_interview_control_preds.csv")
    ct = rd("cnn_cross_task_preds.csv")
    mt = rd("cnn_reading_matched_preds.csv")
    ct["cell"] = ct.src + "->" + ct.tgt

    S = {
        "Exp1 baseline, raw": base[base.variant == "raw"],
        "Exp1b baseline, corrected (CMN-eq <4k)": base[base.variant == "cmn_lt4k"],
        "Noise-floor probe (raw)": nf,
        "CNN reading, raw": rd("cnn_reading_preds.csv"),
        "CNN reading, CMN <4k": rd("cnn_reading_cmn_lt4k_preds.csv"),
        "CNN reading, silence only": rd("cnn_reading_cmn_lt4k_silence_preds.csv"),
        "CNN reading, speech matched to silence length": mt[mt.arm == "speech_matched"],
        "Interview: participant": ic[ic.arm == "participant"],
        "Interview: interviewer-side": ic[ic.arm == "interviewer"],
        "Interview: participant, matched length": ic[ic.arm == "participant_matched"],
    }
    for c in ["R->R", "R->I", "R->X", "I->R", "I->I", "I->X", "X->R", "X->I", "X->X"]:
        S[f"Cross-task {c}"] = ct[ct.cell == c]
    xl = rd("xlsr_preds.csv")   # Exp 5, pretrained XLS-R (frozen), one deterministic run
    for arm in xl.arm.unique():
        S[f"XLS-R {arm}"] = xl[xl.arm == arm]

    rows = []
    print(f"=== pooled AUC, 95% bootstrap CI ({N_BOOT} resamples, stratified) ===")
    print(f"{'':42s} {'n':>4s} {'AUC':>6s}  {'95% CI':>15s}  p(AUC<=0.5)")
    for name, df in S.items():
        r = single(df)
        rows.append(dict(kind="single", name=name, **r))
        print(f"{name:42s} {r['n']:4d} {r['auc']:6.3f}  [{r['lo']:.3f}, {r['hi']:.3f}]  {r['p_chance']:.4f}")

    P = [
        ("CNN reading, CMN <4k", "CNN reading, silence only"),
        ("CNN reading, speech matched to silence length", "CNN reading, silence only"),
        ("CNN reading, raw", "CNN reading, CMN <4k"),
        ("CNN reading, CMN <4k", "Exp1b baseline, corrected (CMN-eq <4k)"),
        ("CNN reading, raw", "Exp1 baseline, raw"),
        ("Interview: interviewer-side", "Interview: participant"),
        ("Interview: interviewer-side", "Interview: participant, matched length"),
        ("Cross-task R->I", "Cross-task R->X"),
        ("Cross-task R->R", "Cross-task R->I"),
        ("XLS-R reading_raw", "XLS-R reading_corrected"),
        ("XLS-R reading_corrected", "CNN reading, CMN <4k"),
        ("XLS-R reading_speech_matched", "XLS-R reading_silence"),
        ("XLS-R interview_interviewer", "XLS-R interview_participant"),
        ("XLS-R interview_interviewer", "XLS-R interview_participant_matched"),
    ]
    print(f"\n=== paired differences, A - B (same recordings) ===")
    print(f"{'A  vs  B':82s} {'n':>4s} {'diff':>7s}  {'95% CI':>17s}  p(diff<=0)")
    for a, b in P:
        r = paired(S[a], S[b])
        rows.append(dict(kind="paired", name=f"{a}  vs  {b}", **r))
        print(f"{a + '  vs  ' + b:82s} {r['n']:4d} {r['diff']:+7.3f}  [{r['lo']:+.3f}, {r['hi']:+.3f}]  {r['p_le0']:.4f}")

    pd.DataFrame(rows).to_csv(os.path.join(RES, "bootstrap_ci.csv"), index=False)
    print(f"\nwrote {os.path.join(RES, 'bootstrap_ci.csv')}")


if __name__ == "__main__":
    main()
