"""Policy switches: can the model reproduce what happened when real evaluation rules changed?

Each documented reform is a change of scoring rule for some share of evaluators, from the rule
before to the rule after. Both rules are settings of the one scoring function (core.Rule), and the
switch uses the same blend of two rules as the reform experiments (strategies.World). Nothing is
added for any particular case. What the rule before a reform was is rarely documented, so every
case is run from several plausible starting rules, at partial and full adoption, and at three
values of time; a prediction counts only if it holds across all of them.

    python cases.py        # about 15 minutes on two cores

Writes results/cases_switch_to_count.csv (any bounded rule to counting: the generic test),
results/cases.csv (one row per reform and setting) and results/cases_paths.csv (yearly means).
"""
from dataclasses import replace
from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd

import core
import strategies as S

SEEDS = range(10)
SWITCH, YEARS = 100, 200          # the rule changes at year 100
EARLY, LATE = (100, 120), (150, 200)
VALUE_OF_TIME = (0.5, 1.0, 2.0)

F = core.FRAMEWORKS
RULES = {
    "nothing counts": core.Rule(bands=((1.0, 0.0),)),            # standing unrelated to papers
    "mean quality": F["Mean quality of all papers"],
    "top-X": F["Top-X (best X by quality)"],
    "pure count": F["Pure count"],
    "tiered points per paper": F["ERA tiers (A* 4, A 3, B 2, C 1)"],
    "Norwegian points": F["Norwegian points (level 2 = 3, level 1 = 1)"],
    "REF-style, best X": F["REF-style, best X (4* 4, 3* 1)"],
}
NOT_FORMULAIC = ("nothing counts", "mean quality", "top-X")     # before a funding formula

# Each reform: the rule after, the possible rules before, and the shares of evaluators adopting.
CASES = {
    "Australia 1993 (publication counts)": ("pure count", NOT_FORMULAIC, (0.5, 1.0)),
    "Czech Republic 2004-2016 (points per output)": ("tiered points per paper", NOT_FORMULAIC, (0.5, 1.0)),
    "Norway 2004, Denmark 2009 (Norwegian model)": ("Norwegian points", NOT_FORMULAIC, (0.5, 1.0)),
    "Spain 1989 (best five outputs in six years)": ("top-X", ("nothing counts", "mean quality"), (0.5, 1.0)),
    "UK RAE 1996 (four outputs, graded)": ("REF-style, best X", ("pure count",), (0.2, 0.5, 0.8)),
    "China 2020 (representative works, no counts)": ("top-X", ("pure count",), (0.2, 0.5, 0.8)),
}

# The generic test: from any rule that holds load bounded to counting.
BOUNDED = ("Norwegian points (level 2 = 3, level 1 = 1)", "REF weights, uncapped (4* 4, 3* 1)",
           "Sum of quality (e.g. total citations)", "Best X, any paper (cap without quality)",
           "Top-X (best X by quality)")


class PolicySwitch(S.World):
    """Evaluators all use `before`; at the switch, a share of them move to `after`.

    The world's base rule is `after` and its alternative rule is `before`, so the share of
    evaluators still using `before` is the reform experiments' `topx_share`."""

    def __init__(self, p, before, after, share_after, start, seed):
        self.alt_rule = before
        super().__init__(p, after, S.Levers(topx_share=1 - share_after), start, seed)
        self.now = S.Levers(topx_share=1.0)

    def record(self, papers, standing):
        super().record(papers, standing)
        # Lowest band: papers outside the top 20% as judged at the start (a lower-tier outlet).
        self.history[-1]["low_band_share"] = float(np.mean(papers["seen"] < self.weak_cut))


def run_switch(args):
    before, after, share, value, seed = args
    p = replace(core.Core(years=YEARS), value_of_time=value)
    h = PolicySwitch(p, before, after, share, SWITCH, seed).run()
    return h[["year", "papers", "quality_per_paper", "low_band_share", "review_load"]]


MEASURES = ["papers", "quality_per_paper", "low_band_share", "review_load"]


def window(h, years):
    return h[(h.year >= years[0]) & (h.year < years[1])][MEASURES].mean()


def compare(rows, keys):
    """Each switched run against the same seed and settings with no switch."""
    runs = pd.DataFrame(rows)
    control = runs[runs.share == 0].drop(columns=["share"])
    out = runs[runs.share > 0].merge(control, on=keys + ["value_of_time", "seed"], suffixes=("", "_c"))
    for when in ("early", "late"):
        for m in MEASURES:
            out[f"{m}_{when}_change"] = out[f"{m}_{when}"] / out[f"{m}_{when}_c"] - 1
    return out[[c for c in out if not c.endswith("_c")]]


def with_windows(label, h, **keys):
    e, l = window(h, EARLY), window(h, LATE)
    return {**keys, **{f"{m}_early": e[m] for m in MEASURES}, **{f"{m}_late": l[m] for m in MEASURES}}


def switch_to_count(pool):
    cells = list(product(BOUNDED, (0.0, 0.2, 0.5, 0.8, 1.0), VALUE_OF_TIME, SEEDS))
    hs = pool.map(run_switch, [(F[b], RULES["pure count"], s, v, seed) for b, s, v, seed in cells])
    rows = [with_windows(None, h, before=b, share=s, value_of_time=v, seed=seed)
            for (b, s, v, seed), h in zip(cells, hs)]
    return compare(rows, ["before"])


def reforms(pool):
    cells = [(case, b, s, v, seed) for case, (after, befores, shares) in CASES.items()
             for b in befores for s in (0.0,) + shares for v in VALUE_OF_TIME for seed in SEEDS]
    hs = pool.map(run_switch, [(RULES[b], RULES[CASES[c][0]], s, v, seed) for c, b, s, v, seed in cells])
    rows = [with_windows(None, h, case=c, before=b, share=s, value_of_time=v, seed=seed)
            for (c, b, s, v, seed), h in zip(cells, hs)]
    paths = pd.concat([h.assign(case=c, before=b, share=s, value_of_time=v, seed=seed)
                       for (c, b, s, v, seed), h in zip(cells, hs)])
    paths = paths.groupby(["case", "before", "share", "value_of_time", "year"])[MEASURES].mean().reset_index()
    return compare(rows, ["case", "before"]), paths


def summary(df, keys):
    changes = [c for c in df if c.endswith("_change")]
    return df.groupby(keys)[changes].mean().reset_index()


if __name__ == "__main__":
    with Pool() as pool:
        generic = switch_to_count(pool)
        cases, paths = reforms(pool)
    summary(generic, ["before", "share", "value_of_time"]).to_csv("results/cases_switch_to_count.csv", index=False)
    s = summary(cases, ["case", "before", "share", "value_of_time"])
    s.to_csv("results/cases.csv", index=False)
    paths.to_csv("results/cases_paths.csv", index=False)
    cols = ["papers_early_change", "papers_late_change", "quality_per_paper_late_change"]
    print(s.groupby("case")[cols].agg(["min", "max"]).round(2).to_string())
