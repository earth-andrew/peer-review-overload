"""Figure: what the model predicts after each documented reform (from results/cases_paths.csv).

    python fig_cases.py      # writes results/fig_cases.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cases import SWITCH

ADOPTION = {"UK RAE 1996 (four outputs, graded)": 0.8, "China 2020 (representative works, no counts)": 0.8}
LABEL = {"Australia 1993 (publication counts)": "Australia 1993: counts",
         "Czech Republic 2004-2016 (points per output)": "Czech Rep. 2004: points per output",
         "Norway 2004, Denmark 2009 (Norwegian model)": "Norway 2004, Denmark 2009",
         "Spain 1989 (best five outputs in six years)": "Spain 1989: best five",
         "UK RAE 1996 (four outputs, graded)": "UK 1996, China 2020: counts to best few (80%)"}
COLOUR = dict(zip(LABEL, ["#ec4647", "#f47230", "#257de0", "#00b894", "#6a4ce2"]))
# China 2020 is the same switch as the UK in 1996 (counting to the best few, 80% adopting): one line.


def relative(paths):
    keys = ["case", "before", "value_of_time", "year"]
    control = paths[paths.share == 0].set_index(keys)
    out = []
    for case in LABEL:
        a = ADOPTION.get(case, 1.0)
        s = paths[(paths.case == case) & (paths.share == a)].set_index(keys)
        r = (s[["papers", "quality_per_paper"]] / control[["papers", "quality_per_paper"]].loc[s.index]).reset_index()
        out.append(r)
    r = pd.concat(out)
    r = r.sort_values("year")
    r[["papers", "quality_per_paper"]] = r.groupby(["case", "before", "value_of_time"])[
        ["papers", "quality_per_paper"]].transform(lambda x: x.rolling(5, min_periods=1).mean())
    return r


def main():
    r = relative(pd.read_csv("results/cases_paths.csv"))
    r = r[r.year >= SWITCH - 10]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharex=True)
    for ax, col, title in zip(axes, ["papers", "quality_per_paper"],
                              ["a  Papers per researcher", "b  Quality per paper"]):
        for case in LABEL:
            g = r[r.case == case].groupby("year")[col]
            lo, mid, hi = g.min() - 1, g.median() - 1, g.max() - 1
            ax.fill_between(mid.index, lo * 100, hi * 100, color=COLOUR[case], alpha=0.15, lw=0)
            ax.plot(mid.index, mid * 100, color=COLOUR[case], lw=2, label=LABEL[case])
        ax.axhline(0, color="#555555", lw=0.8)
        ax.axvline(SWITCH, color="#999999", lw=0.8, ls=":")
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold")
        ax.set_xlabel("Model year (reform at year 100)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#ececec", lw=0.8)
    axes[0].set_ylabel("Change against no reform (%)", fontsize=8)
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig("results/fig_cases.png", dpi=300)


if __name__ == "__main__":
    main()
