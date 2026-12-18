"""Fig. 1: speech models vs recording-setup controls (AUC). Numbers from results.md."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [  # label, AUC, is_control
    ("CNN raw (R)", 0.970, False),
    ("CNN CMN (R)", 0.912, False),
    ("Noise-floor probe (R)", 0.876, True),
    ("Silence-only CNN (R)", 0.815, True),
    ("Participant speech (I)", 0.923, False),
    ("Interviewer-side (I)", 0.993, True),
]
plt.rcParams.update({"font.family": "serif", "font.size": 8})
fig, ax = plt.subplots(figsize=(3.4, 2.2))
y = range(len(rows))[::-1]
for yi, (lab, v, ctl) in zip(y, rows):
    ax.barh(yi, v - 0.5, left=0.5, color="#c0504d" if ctl else "#9a9a9a", height=0.6)
    ax.text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=7)
ax.set_yticks(list(y)); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlim(0.5, 1.04); ax.set_xlabel("AUC (0.5 = chance)")
ax.axvline(0.5, color="black", lw=0.6)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("figures/auc_controls.pdf")
