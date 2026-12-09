"""Appendix figure: review load in each extension, under counting and under top-X, across
that extension's own sensitivity settings (results/ext_*.csv -> results/fig_extensions.png)."""

import matplotlib.pyplot as plt
import pandas as pd

COUNT, TOPX, PARTIAL = "#505050", "#257de0", "#9cc3ef"


def load(name):
    df = pd.read_csv(f"results/ext_{name}.csv")
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].str.strip()
    return df


def series(ax, x, y, colour, label, hollow=False):
    ax.plot(x, y, color=colour, lw=2, marker="o", ms=7, label=label,
            markerfacecolor="white" if hollow else colour, markeredgewidth=2)


def tidy(ax, title, xlabel):
    ax.axhline(1, color="black", lw=1, ls="--")
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylim(0, 5.3)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)


fig, axes = plt.subplots(1, 5, figsize=(17, 4.2), sharey=True)

# 1. Credit for co-authors
ax, d = axes[0], load("credit")
d["setting"] = d.credit.str.replace("credit ", "") + "\n" + d.join_cost.str.replace("join cost ", "")
for ev, colour, label in (("counting", COUNT, "count-based"), ("top-X, all evaluators", TOPX, "top-X")):
    for i, cost in enumerate(sorted(d.join_cost.unique())):     # one segment per join cost
        s = d[(d.evaluation == ev) & (d.join_cost == cost)]
        series(ax, s.setting, s.load_end, colour, label if i == 0 else None)
tidy(ax, "1  Credit for co-authors", "how co-authors are credited; time cost of joining")

# 2. Multi-year windows
ax, d = axes[1], load("window")
d["w"] = d.window.str.replace("window ", "").astype(int)
for ev, per, colour, label, hollow in (
        ("counting", "per year -", COUNT, "count-based", False),
        ("top-X, all evaluators", "per year 2", TOPX, "top-X, best 2 per year", False),
        ("top-X, all evaluators", "per year 1", TOPX, "top-X, best 1 per year", True),
        ("top-X, 80% of evaluators, full sorting", "per year 2", PARTIAL, "top-X at 80%, full sorting", False)):
    s = d[(d.evaluation == ev) & (d.per_year == per)].sort_values("w")
    series(ax, s.w, s.load_end, colour, label, hollow)
ax.set_xticks([1, 3, 5, 7])
tidy(ax, "2  Multi-year windows", "years evaluators look back")

# 3. Capacity bought with care
ax, d = axes[2], load("review")
d = d[d.rule == "pure counting"]
d["noise"] = d.noise_cost.str.replace("noise cost ", "").astype(float)
for cap, shade in (("capacity 1.5", "#9a9a9a"), ("capacity 2.0", "#6e6e6e"), ("capacity 3.0", COUNT)):
    s = d[(d.strategy == "add capacity") & (d.capacity == cap)].sort_values("noise")
    series(ax, s.noise, s.load_end, shade, "count-based, " + cap.replace("capacity ", "capacity ×"))
s = d[d.strategy == "top-X plus capacity"].sort_values("noise")
series(ax, s.noise, s.load_end, TOPX, "top-X, capacity ×2")
tidy(ax, "3  Capacity bought with care", "extra review noise per unit of capacity added")

# 4. Grants
ax, d = axes[3], load("grants")
d = d[d.grant_cost == "grant cost 0.02"]
d["gw"] = d.grant_weight.str.replace("grant weight ", "").astype(float)
for papers, cap, colour, label, hollow in (
        ("papers counted", "grant cap inf", COUNT, "papers count-based, no grant cap", False),
        ("papers counted", "grant cap 1", COUNT, "papers count-based, 1 proposal a year", True),
        ("papers top-X", "grant cap inf", TOPX, "papers top-X, no grant cap", False)):
    s = d[(d.papers == papers) & (d.grant_cap == cap)].sort_values("gw")
    series(ax, s.gw, s.load_end, colour, label, hollow)
ax.set_xticks([0.25, 0.5, 0.8])
tidy(ax, "4  Grants", "weight of grants won in standing")

# 5. Careers
ax, d = axes[4], load("careers")
d["sel"] = d.selection.str.replace("selection ", "").astype(float)
for ev, colour, name in (("counting", COUNT, "count-based"), ("top-X, all evaluators", TOPX, "top-X"),
                         ("top-X, 80% of evaluators, full sorting", PARTIAL, "top-X at 80%, sorted")):
    for copying, hollow in (("copying off", False), ("copying on", True)):
        s = d[(d.evaluation == ev) & (d.copying == copying)].sort_values("sel")
        series(ax, s.sel, s.load_end, colour, f"{name}, {copying}", hollow)
ax.set_xticks([0.25, 0.5, 1.0])
tidy(ax, "5  Careers: exit and hiring", "how strongly exit selects the lowest-ranked")

axes[0].set_ylabel("review load, years 250–299\n(1 = what reviewers are willing to do)", fontsize=9)
for ax in axes[1:4]:
    ax.legend(fontsize=7, frameon=False, loc="upper right")
axes[0].legend(fontsize=7, frameon=False, loc="center right")
axes[4].legend(fontsize=7, frameon=False, loc="center right", bbox_to_anchor=(1, 0.62), ncol=1)
fig.tight_layout()
fig.savefig("results/fig_extensions.png", dpi=300)
