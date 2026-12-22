"""What works in the worlds the policy switches produce?

The case runs (cases.py) show the model reproducing what followed real reforms. Here we take the
worlds those reforms leave behind and try each fix from the strategy experiments in them. Each
case world is the strategy harness itself: the reform's rule for the evaluators who adopted it,
top-X (one of the starting rules the cases sweep) for the rest. So every fix is a setting of the
same eight levers, and nothing is added for any case.

Timeline: top-X for everyone to year 100; the reform at year 100 (adopted by half or all
evaluators); a fix at year 150; measured over years 250-300.

Stated before running, from the main experiments: only fixes that take away what a weak paper
earns stop the rise. Of those, the point-source one (evaluators stop counting) holds when only
some adopt it; the non-point ones (outlets) leak when authors can send weak papers elsewhere.
Fixes that add reviewing capacity or make papers dearer lower load but leave it rising.

    python case_fixes.py     # about 5 minutes on two cores; writes results/case_fixes.csv
"""
from dataclasses import replace
from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd

import core
import strategies as S
from cases import PolicySwitch, RULES

SEEDS = range(10)
SWITCH, FIX, YEARS = 100, 150, 300
END = (250, 300)
VALUE_OF_TIME = (0.5, 1.0, 2.0)
WORLDS = {"publication counts (Australia; UK 1992)": "pure count",
          "points per output (Czech Republic)": "tiered points per paper",
          "Norwegian points (Norway, Denmark)": "Norwegian points"}
ADOPTION = (0.5, 1.0)


def fixes(a):
    """Each fix as lever changes, given the share `a` of evaluators who adopted the reform."""
    kept = 1 - a                      # evaluators still judging by top-X
    stop = lambda s: kept + a * s     # a share s of the reform's evaluators stop counting too
    return {
        "none": {},
        "evaluators stop counting: all": {"topx_share": stop(1.0)},
        "evaluators stop counting: half": {"topx_share": stop(0.5)},
        "evaluators stop counting: half, authors sort": {"topx_share": stop(0.5), "sorting": 1.0},
        "outlets reject weak papers: all": {"gated": 1.0},
        "outlets reject weak papers: three quarters": {"gated": 0.75},
        "outlets reveal, evaluators read: all": {"revealing": 1.0, "reading": 1.0},
        "outlets reveal, evaluators read: half": {"revealing": 1.0, "reading": 0.5},
        "reviewing capacity doubled": {"capacity": 2.0},
        "papers cost twice the time": {"paper_cost": 2.0},
        "40% of researchers hold to X papers": {"committed": 0.4},
    }


class CaseFix(PolicySwitch):
    def __init__(self, p, after, share_after, fix, seed):
        super().__init__(p, RULES["top-X"], RULES[after], share_after, SWITCH, seed)
        self.fix = replace(self.levers, **fix)

    def learn(self, standing, free):
        super().learn(standing, free)
        if self.year == FIX - 1:      # the fix applies from year FIX
            self.now = self.fix
            self.committed = self.rng.random(self.p.n) < self.fix.committed
            self.k[self.committed] = S.X


def one(args):
    world, a, fix, value, seed = args
    p = replace(core.Core(years=YEARS), value_of_time=value)
    h = CaseFix(p, WORLDS[world], a, fixes(a)[fix], seed).run()
    end = h[(h.year >= END[0]) & (h.year < END[1])]
    late = h[h.year >= 200]
    trend = np.polyfit(late.year, late.review_load, 1)[0] * 100
    return {"world": world, "adoption": a, "fix": fix, "value_of_time": value, "seed": seed,
            "load_at_fix": h.loc[h.year == FIX - 1, "review_load"].item(),
            "load_end": end.review_load.mean(), "trend_per_century": trend,
            "papers_end": end.papers.mean(), "quality_per_paper_end": end.quality_per_paper.mean()}


if __name__ == "__main__":
    cells = list(product(WORLDS, ADOPTION, fixes(1.0), VALUE_OF_TIME, SEEDS))
    with Pool() as pool:
        runs = pd.DataFrame(pool.map(one, cells, chunksize=4))
    runs.to_csv("results/case_fixes_runs.csv", index=False)
    s = runs.groupby(["world", "adoption", "fix"]).agg(
        load_at_fix=("load_at_fix", "mean"), load_end=("load_end", "mean"),
        load_end_max=("load_end", "max"), trend=("trend_per_century", "mean"),
        trend_max=("trend_per_century", "max"), share_rising=("trend_per_century", lambda t: (t > 0.05).mean()),
        quality_per_paper=("quality_per_paper_end", "mean")).reset_index()
    s.to_csv("results/case_fixes.csv", index=False)
    print(s.round(2).to_string())
