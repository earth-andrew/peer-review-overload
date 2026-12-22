"""Policy switches: can the model reproduce what happened when real evaluation rules changed?

Australia (from the mid-1990s) funded universities partly by counting publications, and
universities passed that on to staff in many ways. In the model this is a change of rule for
some share of evaluators, from a rule that holds load bounded to counting papers. Nothing new
is added: the switch uses the same lever grammar as every other experiment (strategies.World),
started from a different rule. The test is whether the predicted pattern (more papers per
researcher, lower quality per paper, more papers in the lowest band, against an unswitched
comparison) follows from the core condition across every plausible setting, not from a fit.

    python cases.py        # about 10 minutes on two cores
"""
from dataclasses import replace
from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd

import core
import strategies as S

SEEDS = range(10)
SWITCH, YEARS = 100, 200          # rule changes at year 100; compare years 150-199
COUNT = core.FRAMEWORKS["Pure count"]

# Rules that hold load bounded before the switch (Fig. 2b): floors, caps and quality sums.
BEFORE = {name: core.FRAMEWORKS[name] for name in (
    "Norwegian points (level 2 = 3, level 1 = 1)",
    "REF weights, uncapped (4* 4, 3* 1)",
    "Sum of quality (e.g. total citations)",
    "Best X, any paper (cap without quality)",
    "Top-X (best X by quality)",
)}
ADOPTION = (0.2, 0.5, 0.8, 1.0)   # share of evaluators who switch to counting
VALUE_OF_TIME = (0.5, 1.0, 2.0)   # how much researchers weigh free time against standing


class PolicySwitch(S.World):
    """Evaluators start with `before` and, at the switch, a share of them move to counting.

    The same blend of two rules as in the reform experiments: `topx_share` is the share of
    evaluators using the non-counting rule, here `before` rather than top-X."""

    def __init__(self, p, before, share_after, start, seed):
        self.alt_rule = before
        super().__init__(p, COUNT, S.Levers(topx_share=1 - share_after), start, seed)
        self.now = S.Levers(topx_share=1.0)     # before the switch, every evaluator uses `before`

    def record(self, papers, standing):
        super().record(papers, standing)
        # Lowest band: papers outside the top 20% as judged at the start (a lower-tier outlet).
        self.history[-1]["low_band_share"] = float(np.mean(papers["seen"] < self.weak_cut))


def one(args):
    before, share, value, seed = args
    p = replace(core.Core(years=YEARS), value_of_time=value)
    h = PolicySwitch(p, BEFORE[before], share, SWITCH, seed).run()
    late = h[h.year >= YEARS - 50]
    return {"before": before, "adoption": share, "value_of_time": value, "seed": seed,
            "papers": late.papers.mean(), "quality_per_paper": late.quality_per_paper.mean(),
            "low_band_share": late.low_band_share.mean(), "review_load": late.review_load.mean()}


def sweep(pool):
    cells = list(product(BEFORE, (0.0,) + ADOPTION, VALUE_OF_TIME, SEEDS))   # 0.0 = no switch
    runs = pd.DataFrame(pool.map(one, cells))
    control = runs[runs.adoption == 0].drop(columns="adoption")
    switched = runs[runs.adoption > 0].merge(control, on=["before", "value_of_time", "seed"],
                                              suffixes=("", "_control"))
    for m in ("papers", "quality_per_paper", "low_band_share", "review_load"):
        switched[m + "_change"] = switched[m] / switched[m + "_control"] - 1
    return runs, switched


def summary(switched):
    """Per setting: mean change against the same seed without a switch, and whether the
    predicted direction holds in every seed."""
    g = switched.groupby(["before", "adoption", "value_of_time"])
    out = g[["papers_change", "quality_per_paper_change", "low_band_share_change"]].mean()
    out["all_seeds_as_predicted"] = g.apply(lambda d: bool(
        (d.papers_change > 0).all() and (d.quality_per_paper_change < 0).all()
        and (d.low_band_share_change > 0).all()))
    return out.reset_index()


if __name__ == "__main__":
    with Pool() as pool:
        runs, switched = sweep(pool)
    runs.to_csv("results/cases_australia_runs.csv", index=False)
    s = summary(switched)
    s.to_csv("results/cases_australia.csv", index=False)
    print(s.round(3).to_string(index=False))
    print(f"\nPredicted pattern in every seed: {s.all_seeds_as_predicted.sum()} of {len(s)} settings")
