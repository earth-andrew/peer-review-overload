"""Figure 1: the condition. (a) What a weak paper earns against how many papers count;
(b) the twelve frameworks, by year 300 (results/core_map_fixed.csv, results/core_frameworks.csv)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

m = pd.read_csv("results/core_map_fixed.csv")
f = pd.read_csv("results/core_frameworks.csv")

fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})

# (a) one line per number of papers that count
for best, colour, label in (("all", "#505050", "every paper counts"), ("4", "#9cc3ef", "best 4 count"),
                            ("2", "#257de0", "best 2 count (top-X)")):
    s = m[m.papers_that_count.astype(str) == best].sort_values("weak_paper_worth")
    a.plot(s.weak_paper_worth, s.review_load, color=colour, lw=2, marker="o", ms=6, label=label)
a.axhline(1, color="black", lw=1, ls="--")
a.text(0.45, 0.95, "reviewers at capacity", ha="left", va="top", fontsize=8)
a.set_xlabel("what a weak paper earns, relative to a strong one", fontsize=9)
a.set_ylabel("review load, years 250–299\n(1 = what reviewers are willing to do)", fontsize=9)
a.set_title("a  The condition", loc="left", fontsize=10, fontweight="bold")
a.legend(frameon=False, fontsize=8, loc="center right")

# (b) frameworks, grouped by what they pay a weak paper
group = {"Pure count": "pays every paper", "ERA tiers (A* 4, A 3, B 2, C 1)": "pays every paper",
         "Cash per paper (steep tiers)": "pays every paper", "Count, approved outlets only": "pays weak papers little or nothing",
         "Norwegian points (level 2 = 3, level 1 = 1)": "pays weak papers little or nothing",
         "REF weights, uncapped (4* 4, 3* 1)": "pays weak papers little or nothing", "Sum of quality (e.g. total citations)": "pays weak papers little or nothing",
         "Mean quality of all papers": "pays weak papers little or nothing"}
colours = {"pays every paper": "#505050", "pays weak papers little or nothing": "#9cc3ef", "counts the best 2": "#257de0"}
f["group"] = f.framework.map(group).fillna("counts the best 2")
f["label"] = f.framework.str.replace(r" \(.*\)", "", regex=True)
f = f.sort_values("review_load")
y = np.arange(len(f))
b.barh(y, f.review_load, color=[colours[g] for g in f.group], height=0.7, edgecolor="white")
for yi, (load, trend) in enumerate(zip(f.review_load, f.trend_per_century)):
    b.text(load + 0.05, yi, f"{load:.2f}" + ("  still rising" if trend > 0.1 else ""), va="center", fontsize=8)
b.set_yticks(y, f.label, fontsize=8)
b.axvline(1, color="black", lw=1, ls="--")
b.set_xlabel("review load, years 250–299", fontsize=9)
b.set_title("b  Twelve evaluation frameworks", loc="left", fontsize=10, fontweight="bold")
b.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colours.values()], colours.keys(),
         frameon=False, fontsize=8, loc="lower right")
b.set_xlim(0, 5)

for ax in (a, b):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)
a.grid(axis="y", color="#e6e6e6", lw=0.8); a.set_axisbelow(True)
fig.tight_layout()
fig.savefig("results/fig_condition.png", dpi=300)
