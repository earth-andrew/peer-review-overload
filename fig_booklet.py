"""Figures for the model booklet (results/booklet_*.csv -> results/booklet_*.png)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

COLOUR = {"counting": "#505050", "top-X": "#257de0"}
LABEL = {
    "skill_sd": "spread of skill", "idea_sd": "spread of ideas' promise", "ideas_per_year": "ideas a year",
    "value_of_time": "value of time (mean)", "value_sd": "spread of value of time",
    "alpha": "returns to time", "overhead": "overhead per paper", "min_time": "least time per paper",
    "luck_sd": "luck", "reviews_per_paper": "reviews per paper", "willing": "reviews willing a year",
    "time_per_review": "time per review", "judge_sd": "review noise", "overload_noise": "noise from overload",
    "reciprocity": "review for own papers", "learn": "share comparing a year", "copy_noise": "copy error",
    "n": "researchers", "X": "X (papers top-X counts)", "strong_share": "share counted strong",
    "gated": "share of outlets gating", "start": "year top-X adopted",
    "knowledge_exponent": "knowledge exponent",
}


def tidy(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)


def fmt(v):
    if isinstance(v, (bool, np.bool_)) or v in ("True", "False"):
        return "on" if str(v) == "True" else "off"
    f = float(v)
    return f"{int(f):,}" if f == int(f) and f >= 1 else f"{f:g}"


def section_figure(oat, section, path):
    d = oat[oat.section == section]
    params = list(dict.fromkeys(d.parameter))
    fig, axes = plt.subplots(2, len(params), figsize=(2.6 * len(params) + 0.6, 5.4), squeeze=False)
    rng = np.random.default_rng(0)
    for j, param in enumerate(params):
        e = d[d.parameter == param]
        values = list(dict.fromkeys(e.value))
        for i, (outcome, ylabel) in enumerate((("load_end", "review load"), ("knowledge_end", "knowledge"))):
            ax = axes[i, j]
            for r, shift in (("counting", -0.15), ("top-X", 0.15)):
                med = []
                for x, v in enumerate(values):
                    y = e[(e.value == v) & (e.rule == r)][outcome].values
                    ax.scatter(x + shift + rng.uniform(-0.06, 0.06, y.size), y, s=9, color=COLOUR[r],
                               alpha=0.45, linewidths=0)
                    med.append(np.median(y))
                ax.plot(np.arange(len(values)) + shift, med, color=COLOUR[r], lw=1.8,
                        label=r if (i == 0 and j == 0) else None)
            if outcome == "load_end":
                ax.axhline(1, color="black", lw=0.8, ls="--")
            ticks = [fmt(v) + ("*" if e[e.value == v].default.iloc[0] else "") for v in values]
            ax.set_xticks(range(len(values)), ticks)
            ax.set_ylim(bottom=0)
            if i == 1:
                ax.set_xlabel(LABEL.get(param, param), fontsize=8)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=8)
            tidy(ax)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.005, "* default.  Dots: one seed each (10 per setting). Lines: medians. "
             "Dashed: reviewers at capacity. Years 250–299.", fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def trajectories(traj, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, (col, label) in zip(axes, (("review_load", "review load"), ("papers", "papers per researcher a year"),
                                       ("knowledge", "knowledge per researcher"))):
        for r in ("counting", "top-X"):
            t = traj[traj.rule == r]
            for _, s in t.groupby("seed"):
                ax.plot(s.year, s[col], color=COLOUR[r], lw=0.6, alpha=0.35)
            ax.plot(*t.groupby("year")[col].median().reset_index().values.T, color=COLOUR[r], lw=2, label=r)
        if col == "review_load":
            ax.axhline(1, color="black", lw=0.8, ls="--")
        ax.axvline(50, color="#999999", lw=0.8, ls=":")
        ax.set_title(label, loc="left", fontsize=9)
        ax.set_xlabel("model year", fontsize=8)
        tidy(ax)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].text(52, axes[0].get_ylim()[1] * 0.95, "top-X adopted", fontsize=7, color="#777777", va="top")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def global_figure(lhs, ranges, path):
    w = lhs.pivot(index="draw", columns="rule", values="load_end")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    bins = np.linspace(0, max(5.2, w.values.max()), 40)
    for r in ("counting", "top-X"):
        axes[0].hist(w[r], bins=bins, color=COLOUR[r], alpha=0.7, label=r)
    axes[0].axvline(1, color="black", lw=0.8, ls="--")
    axes[0].set_xlabel("review load, years 250–299", fontsize=8)
    axes[0].set_ylabel("draws", fontsize=8)
    axes[0].set_title("a  Distribution over 300 random draws", loc="left", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    ax = axes[1]
    ax.scatter(w["counting"], w["top-X"], s=10, color="#257de0", alpha=0.6, linewidths=0)
    top = max(w.values.max(), 1) * 1.05
    ax.plot([0, top], [0, top], color="#999999", lw=0.8)
    ax.axhline(1, color="black", lw=0.8, ls="--")
    ax.axvline(1, color="black", lw=0.8, ls="--")
    ax.set_xlabel("load under counting", fontsize=8)
    ax.set_ylabel("load under top-X", fontsize=8)
    ax.set_title("b  Same draw, both rules (grey line: equal)", loc="left", fontsize=9)
    # c: rank correlation of each parameter with each outcome
    ax = axes[2]
    params = list(ranges)
    gap = np.log(w["counting"] / w["top-X"])
    draws = lhs[lhs.rule == "counting"].set_index("draw").loc[w.index]
    rows = []
    for prm in params:
        rows.append((prm, spearmanr(draws[prm], w["counting"])[0], spearmanr(draws[prm], w["top-X"])[0],
                     spearmanr(draws[prm], gap)[0]))
    c = pd.DataFrame(rows, columns=["parameter", "counting", "top-X", "gap"])
    c = c.reindex(c[["counting", "top-X"]].abs().max(axis=1).sort_values().index)
    y = np.arange(len(c))
    ax.scatter(c["counting"], y, color=COLOUR["counting"], s=28, label="load under counting", zorder=3)
    ax.scatter(c["top-X"], y, color=COLOUR["top-X"], s=28, label="load under top-X", zorder=3)
    ax.scatter(c["gap"], y, facecolors="white", edgecolors="#b5651d", s=28, label="counting ÷ top-X", zorder=3)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_yticks(y, [LABEL.get(p, p) for p in c.parameter], fontsize=7)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("rank correlation with the outcome", fontsize=8)
    ax.set_title("c  Which parameters matter", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    for a in axes:
        tidy(a)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return w, c


if __name__ == "__main__":
    from booklet import RANGES
    oat = pd.read_csv("results/booklet_oat.csv")
    trajectories(pd.read_csv("results/booklet_traj.csv"), "results/booklet_trajectories.png")
    for section in dict.fromkeys(oat.section):
        section_figure(oat, section, f"results/booklet_{section.split()[0].lower()}.png")
    w, c = global_figure(pd.read_csv("results/booklet_lhs.csv"), RANGES, "results/booklet_global.png")
    import shutil  # the figures docs/sensitivity_analysis.md shows
    for name in ("trajectories", "researchers", "writing", "reviewing", "learning", "evaluation",
                 "measurement", "global"):
        shutil.copy(f"results/booklet_{name}.png", f"docs/figures/sensitivity_{name}.png")
    print(c.round(2).to_string(index=False))
    print("counting > 1:", (w["counting"] > 1).mean(), " top-X < 1:", (w["top-X"] < 1).mean(),
          " top-X < counting:", (w["top-X"] < w["counting"]).mean())
