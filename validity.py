"""
The validity envelope: how often the model reproduces each documented pattern, and each of
its own claims, across the sensitivity runs (results/booklet_oat.csv, booklet_lhs.csv).

    python validity.py       # results/validity_envelope.csv, results/validity_failures.csv
"""

import numpy as np
import pandas as pd

# Each check is a function of one run's row under counting (c) and, where needed, the same
# setting and seed under top-X (x). Thresholds are deliberately loose: the model is a toy.
CHECKS = {
    "Output per researcher rises under counting (Hanson et al. 2024)":
        lambda c, x: c.papers_end > 1.5 * c.papers_early,
    "Review load rises under counting (Kovanis et al. 2016b)":
        lambda c, x: c.load_end > 1.5 * c.load_early,
    "Counting raises output while lowering quality per paper (Butler 2003)":
        lambda c, x: (c.papers_end > 1.5 * c.papers_early) & (c.quality_end < c.quality_early),
    "Counting ends over capacity":
        lambda c, x: c.load_end > 1,
    "Counting still rising, or at the ceiling on papers a year":
        lambda c, x: (c.trend_per_century > 0.1) | (c.papers_end > 0.9 * c.ceiling),
    "Top-X stops growth in papers per researcher after adoption":
        lambda c, x: x.papers_end <= x.papers_before * 1.05,
    "Top-X no longer rising":
        lambda c, x: x.trend_per_century <= 0.1,
    "Top-X below capacity":
        lambda c, x: x.load_end < 1,
    "Top-X lower load than counting":
        lambda c, x: x.load_end < c.load_end,
}


def paired(df, keys):
    c = df[df.rule == "counting"].set_index(keys)
    x = df[df.rule == "top-X"].set_index(keys)
    return c, x.loc[c.index]


def ceiling(df):
    overhead = df.get("overhead", pd.Series(0.05, index=df.index)).fillna(0.05)
    ideas = df.get("ideas_per_year", pd.Series(20, index=df.index)).fillna(20)
    return np.minimum(1 / overhead, ideas)


if __name__ == "__main__":
    oat = pd.read_csv("results/booklet_oat.csv")
    lhs = pd.read_csv("results/booklet_lhs.csv")
    # one-at-a-time: the parameter swept sets the ceiling where it is overhead or ideas_per_year
    oat["overhead"] = np.where(oat.parameter == "overhead", pd.to_numeric(oat.value, errors="coerce"), 0.05)
    oat["ideas_per_year"] = np.where(oat.parameter == "ideas_per_year", pd.to_numeric(oat.value, errors="coerce"), 20)
    oat = oat[oat.parameter != "knowledge_exponent"]        # changes no behaviour; would double-count defaults
    oc, ox = paired(oat, ["parameter", "value", "seed"])
    oc["ceiling"] = ceiling(oc)
    lc, lx = paired(lhs, ["draw"])
    lc["ceiling"] = ceiling(lc)
    rows, fails = [], []
    for name, check in CHECKS.items():
        o, l = check(oc, ox), check(lc, lx)
        rows.append({"check": name, "one_at_a_time": o.mean(), "random_draws": l.mean(),
                     "runs_oat": o.size, "draws": l.size})
        f = (~o).groupby(level=["parameter", "value"]).mean()
        for (prm, val), share in f[f > 0].items():
            fails.append({"check": name, "parameter": prm, "value": val, "share_failing": share})
    pd.DataFrame(rows).to_csv("results/validity_envelope.csv", index=False)
    pd.DataFrame(fails).to_csv("results/validity_failures.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(fails).round(2).to_string(index=False))
