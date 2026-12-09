"""What people propose (Bluesky, 2023-2026, results/fig_bluesky.png) and what each kind of proposal
does in the model (results/fig_reforms.png),
all from one harness (strategies.py) under realistic conditions: outlets that take any paper can
grow, researchers face the evaluators they work for.

    python fig_proposals.py      (after python strategies.py)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ACTORS = {"reviewers": "#8c8c8c", "researchers": "#00a383", "outlets": "#f47230", "evaluators": "#257de0",
          "not in the grammar": "#d9d9d9"}
BLUESKY = {  # category: (label, actor)
    "publisher_reform": ("Reform publishers", "outlets"),
    "open_review": ("Open review", "outlets"),
    "pay_reviewers": ("Pay reviewers", "reviewers"),
    "submission_caps": ("Publish less / cap submissions", "researchers"),
    "evaluate_best_work": ("Judge best work", "evaluators"),
    "publish_review_curate": ("Publish, then curate", "outlets"),
    "review_credit": ("Credit for reviewing", "reviewers"),
    "portable_review": ("Reviews travel with paper", "reviewers"),
    "expand_reviewer_pool": ("More reviewers", "reviewers"),
    "submission_fees": ("Submission fees", "not in the grammar"),
    "reciprocity_rule": ("Review for own papers", "researchers"),
    "ai_review_assist": ("AI-assisted review", "reviewers"),
    "desk_rejection": ("Desk rejection", "reviewers"),
    "faster_deadlines": ("Faster deadlines", "not in the grammar"),
}

bsky = pd.read_csv("results/bluesky_interventions.csv")
bsky = bsky[bsky.intervention.isin(BLUESKY)].sort_values("authors")
st = pd.read_csv("results/strategies.csv")
st = st[st.world == "pure counting"].set_index(["strategy", "strength"])
lk = pd.read_csv("results/strategies_leakage.csv").set_index(["strategy", "leakage", "adoption"])


def s(name, strength):
    return st.loc[(name, strength)]


def l(name, leak, a):
    return lk.loc[(name, leak, a)]


def seeds(row):
    return row[[c for c in row.index if c.startswith("load_seed_")]].values.astype(float)


CAP = "Add reviewing capacity (pay, credit, AI help, more reviewers, portable reviews, desk rejection)"
MODEL = [  # (label, actor, result row: seed-averaged load, trend and each seed's load)
    ("No reform", None, s("No change", "-")),
    ("Reviewing capacity x1.5", "reviewers", s(CAP, "capacity x1.5")),
    ("Reviewing capacity x3", "reviewers", s(CAP, "capacity x3.0")),
    ("Restraint, 20% of researchers", "researchers", s("Publish less by personal restraint", "20% committed")),
    ("Restraint, 40% of researchers", "researchers", s("Publish less by personal restraint", "40% committed")),
    ("Publisher reform, 90% of outlets", "outlets", l("Publisher reform (outlets reject weak papers)", "free entry", 0.8)),
    ("Open review, 80% of outlets, all read", "outlets", l("Open review by outlets (all evaluators read)", "free entry", 0.8)),
    ("Publish, then curate, all read", "outlets", s("Publish, then curate (gated outlets drop the gate and publish assessments)",
                                                     "100% read, entry free")),
    ("Top-X, 80% of evaluators, full sorting", "evaluators", l("Top-X by evaluators", "full sorting", 0.8)),
    ("Top-X, 80% of evaluators, no sorting", "evaluators", l("Top-X by evaluators", "no sorting", 0.8)),
    ("Top-X, all evaluators", "evaluators", l("Top-X by evaluators", "no sorting", 1.0)),
]



def legend(fig):
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ACTORS.values()]
    fig.legend(handles, [f"acts through {a}" if a != "not in the grammar" else a for a in ACTORS],
               loc="lower center", ncol=3, frameon=False, fontsize=9)


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)


# What people propose (paper Fig. 1)
fig, ax = plt.subplots(figsize=(7.5, 6.2))
tidy(ax)
labels = [BLUESKY[i][0] for i in bsky.intervention]
colours = [ACTORS[BLUESKY[i][1]] for i in bsky.intervention]
bars = ax.barh(labels, bsky.authors, color=colours, height=0.7)
for bar, checked in zip(bars, bsky.checked):
    if not checked:
        bar.set_hatch("///")
        bar.set_edgecolor("white")
for y, (v, checked) in enumerate(zip(bsky.authors, bsky.checked)):
    ax.text(v + 4, y, f"{v}" + ("" if checked else "*"), va="center", fontsize=9)
ax.set_title("What people propose\nBluesky authors, Jul 2023 to Dec 2026, adjusted for keyword\n"
             "precision (hatched, *: rule not checked, raw count)", loc="left", fontsize=10.5)
ax.set_xlabel("distinct authors (estimated)")
legend(fig)
fig.subplots_adjust(bottom=0.2, left=0.33, right=0.95, top=0.85)
fig.savefig("results/fig_bluesky.png", dpi=300)

# What each kind of proposal does in the model (paper Fig. 3): every seed, and the mean
fig, ax = plt.subplots(figsize=(7.5, 6.2))
tidy(ax)
rng = np.random.default_rng(0)
y = np.arange(len(MODEL))[::-1]
none = seeds(MODEL[0][2])
ax.axvspan(none.min(), none.max(), color="#eeeeee", zorder=0)
for yy, (label, actor, row) in zip(y, MODEL):
    colour = "#505050" if actor is None else ACTORS[actor]
    v = seeds(row)
    ax.scatter(v, yy + rng.uniform(-0.15, 0.15, v.size), s=14, color=colour, alpha=0.55, linewidths=0)
    ax.plot([row.load_end] * 2, [yy - 0.3, yy + 0.3], color=colour, lw=2.5)
    ax.text(5.05, yy, f"{row.load_end:.2f}" + ("  rising" if row.trend_per_century > 0.1 else "  stopped"),
            va="center", fontsize=8.5)
ax.set_yticks(y, [m[0] for m in MODEL], fontsize=9)
ax.axvline(1, color="black", lw=1, ls="--")
ax.text(1.03, y[0] + 0.55, "reviewers at capacity", fontsize=8.5)
ax.set_xlim(0, 5)
ax.set_title("What each kind of proposal does in the model\nreview load, years 250-299, pure counting; outlets that take any\n"
             "paper can grow. Dots: seeds; ticks: mean; grey band: no reform", loc="left", fontsize=10.5)
ax.set_xlabel("review load (1 = what reviewers are willing to do)")
legend(fig)
fig.subplots_adjust(bottom=0.2, left=0.4, right=0.86, top=0.85)
fig.savefig("results/fig_reforms.png", dpi=300)
