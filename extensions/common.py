"""Shared runner for the extensions: the same horizon, seeds and measures as strategies.py."""

import numpy as np
import pandas as pd

import core
import strategies as S


def base_params(**overrides):
    return core.Core(years=300, overload_noise=1.0, **overrides)


def run_cases(cases, seeds=range(10), last=50, extra=()):
    """cases: {label: (World subclass, Levers, rule name, Core params, world kwargs)}.
    Returns one row per case with the harness's measures, plus any `extra` history columns."""
    rows = []
    for label, (world, levers, rule, p, kw) in cases.items():
        hs = [world(p, S.BASELINES[rule], levers, seed=s, **kw).run() for s in seeds]
        load = np.mean([h.review_load.values for h in hs], axis=0)
        row = {"case": label, "load_end": load[-last:].mean(),
               "trend_per_century": 100 * np.polyfit(np.arange(100), load[-100:], 1)[0],
               "papers_end": np.mean([h.papers.values[-last:].mean() for h in hs]),
               "knowledge_end": np.mean([h.knowledge.values[-last:].mean() for h in hs])}
        for col in extra:
            row[col] = np.mean([h[col].values[-last:].mean() for h in hs])
        rows.append(row)
    return pd.DataFrame(rows)
