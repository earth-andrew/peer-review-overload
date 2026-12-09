"""
Sensitivity runs for the model booklet: every parameter of the harness swept one at a time
around its default, under counting and under top-X (all evaluators, from year 50), ten seeds
each; then every continuous parameter drawn at random together (Latin hypercube).

    python booklet.py        # results/booklet_oat.csv, booklet_lhs.csv, booklet_traj.csv
"""

from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

import core
import strategies as S

DEFAULT = core.Core(years=300, overload_noise=1.0)
RULES = {"counting": S.Levers(), "top-X": S.Levers(topx_share=1.0)}
SEEDS = range(10)

# (section, parameter, values); the default is always among the values.
SWEEPS = [
    ("Researchers", "skill_sd", (0.1, 0.2, 0.4, 0.8)),
    ("Researchers", "idea_sd", (0.0, 0.25, 0.5, 1.0)),
    ("Researchers", "ideas_per_year", (5, 10, 20, 40)),
    ("Researchers", "value_of_time", (0.0, 0.5, 1.0, 2.0, 5.0)),
    ("Researchers", "value_sd", (0.0, 0.25, 0.5, 1.0)),
    ("Writing and quality", "alpha", (0.0, 0.2, 0.5, 0.8)),
    ("Writing and quality", "overhead", (0.025, 0.05, 0.1)),
    ("Writing and quality", "min_time", (0.001, 0.01, 0.05)),
    ("Writing and quality", "luck_sd", (0.25, 0.5, 1.0)),
    ("Reviewing", "reviews_per_paper", (1, 2, 3)),
    ("Reviewing", "willing", (4.0, 8.0, 16.0)),
    ("Reviewing", "time_per_review", (0.0, 0.01, 0.03)),
    ("Reviewing", "judge_sd", (0.1, 0.3, 0.6, 0.9)),
    ("Reviewing", "overload_noise", (0.0, 1.0, 2.0)),
    ("Reviewing", "reciprocity", (False, True)),
    ("Learning", "learn", (0.05, 0.1, 0.2, 0.5)),
    ("Learning", "copy_noise", (0.01, 0.05, 0.1, 0.2)),
    ("Learning", "n", (250, 1000, 4000)),
    ("Evaluation", "X", (1, 2, 3, 4)),
    ("Evaluation", "strong_share", (0.1, 0.2, 0.3)),
    ("Evaluation", "gated", (0.0, 0.5, 0.9)),
    ("Evaluation", "start", (25, 50, 100)),
    ("Measurement", "knowledge_exponent", (1.0, 1.5, 2.0)),
]
DEFAULTS = {"X": S.X, "strong_share": S.STRONG_SHARE, "gated": 0.5, "start": 50}

# Ranges for the random draws: every continuous parameter at once.
RANGES = {"skill_sd": (0.1, 0.8), "idea_sd": (0.0, 1.0), "value_of_time": (0.0, 3.0),
          "value_sd": (0.0, 1.0), "alpha": (0.0, 0.8), "overhead": (0.025, 0.1),
          "luck_sd": (0.25, 1.0), "judge_sd": (0.1, 0.9), "overload_noise": (0.0, 2.0),
          "learn": (0.05, 0.5), "copy_noise": (0.01, 0.2), "willing": (4.0, 16.0),
          "time_per_review": (0.0, 0.03)}


def run_one(settings, rule, seed, last=50):
    """One run with `settings` (Core fields plus X, strong_share, gated, start)."""
    s = dict(settings)
    x, strong, gated, start = (s.pop(k, DEFAULTS[k]) for k in ("X", "strong_share", "gated", "start"))
    S.X, S.STRONG_SHARE = x, strong
    S.TOPX = replace(core.FRAMEWORKS["Top-X (best X by quality)"], best=x)
    p = replace(DEFAULT, **s)
    levers = replace(RULES[rule], gated=gated)
    h = S.simulate(p, S.BASELINES["pure counting"], levers, start=start, seed=seed)
    load = h.review_load.values
    early, before = slice(0, 10), slice(start - 10, start)   # first decade; decade before the reform
    return {"load_early": load[early].mean(), "load_before": load[before].mean(),
            "papers_early": h.papers.values[early].mean(), "papers_before": h.papers.values[before].mean(),
            "quality_early": h.quality_per_paper.values[early].mean(),
            "quality_end": h.quality_per_paper.values[-last:].mean(),
            "load_end": load[-last:].mean(),
            "trend_per_century": 100 * np.polyfit(np.arange(100), load[-100:], 1)[0],
            "papers_end": h.papers.values[-last:].mean(),
            "knowledge_end": h.knowledge.values[-last:].mean(),
            "free_time_end": h.free_time.values[-last:].mean()}


def oat_task(args):
    section, param, value, rule, seed = args
    return {"section": section, "parameter": param, "value": value, "rule": rule, "seed": seed,
            "default": value == DEFAULTS.get(param, getattr(DEFAULT, param, None)),
            **run_one({param: value}, rule, seed)}


def lhs_task(args):
    i, draw, rule = args
    return {"draw": i, "rule": rule, **draw, **run_one(draw, rule, seed=i)}


def traj_task(args):
    rule, seed = args
    h = S.simulate(DEFAULT, S.BASELINES["pure counting"], RULES[rule], seed=seed)
    return pd.DataFrame({"rule": rule, "seed": seed, "year": h.year, "review_load": h.review_load,
                         "papers": h.papers, "knowledge": h.knowledge, "free_time": h.free_time})


def latin_hypercube(n, rng):
    draws = []
    cols = {k: lo + (hi - lo) * (rng.permutation(n) + rng.random(n)) / n for k, (lo, hi) in RANGES.items()}
    for i in range(n):
        draws.append({k: float(v[i]) for k, v in cols.items()})
    return draws


if __name__ == "__main__":
    with Pool() as pool:
        traj = pd.concat(pool.map(traj_task, [(r, s) for r in RULES for s in SEEDS]))
        traj.to_csv("results/booklet_traj.csv", index=False)
        tasks = [(sec, p, v, r, s) for sec, p, vals in SWEEPS for v in vals for r in RULES for s in SEEDS]
        pd.DataFrame(pool.map(oat_task, tasks, chunksize=4)).to_csv("results/booklet_oat.csv", index=False)
        draws = latin_hypercube(300, np.random.default_rng(1))
        tasks = [(i, d, r) for i, d in enumerate(draws) for r in RULES]
        pd.DataFrame(pool.map(lhs_task, tasks, chunksize=4)).to_csv("results/booklet_lhs.csv", index=False)
