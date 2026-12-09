"""
Extension 2: evaluation over several years (multi-year windows, as in the Rule of Five).

Question: real top-X rules look back over several years (best 4 over 7 years in the UK REF,
best 5 in the Rule of Five). Does a window let researchers bunch output, or blunt the signal
that makes the cap work? And does the cap's tightness (papers counted per year of window)
matter more than its form?

Adds one lever to the grammar:
  evaluators   window        years of papers an evaluator looks at (1 = the main model)
and reads the cap's tightness as `per_year`: top-X counts the best round(per_year * window)
papers in the window, so window 5 with per_year 1 is the Rule of Five.

Overrides: score only. Counting evaluators sum (or band) every paper in the window; top-X
evaluators take the best papers in it. Writing, reviewing and learning are the main model's.
"""

from collections import deque
from dataclasses import replace

import numpy as np

import core
import strategies as S
from extensions.common import base_params, run_cases


class WindowWorld(S.World):
    def __init__(self, p, rule, levers=S.Levers(), start=50, seed=0, window=1, per_year=S.X):
        super().__init__(p, rule, levers, start, seed)
        self.window = window
        self.topx = replace(S.TOPX, best=max(1, round(per_year * window)))
        self.past = deque(maxlen=window)     # (author, seen, earns, published_seen) per year

    def score(self, papers, earns, published_seen):
        self.past.append((papers["author"], papers["seen"], earns, published_seen))
        return super().score(papers, earns, published_seen)

    def window_papers(self, column):
        return np.concatenate([year[0] for year in self.past]), np.concatenate([year[column] for year in self.past])

    def counting_scores(self, papers, earns):
        author, seen = self.window_papers(1)
        _, value = self.window_papers(2)
        return core.scores(author, seen, self.p.n, self.rule, self.cuts, value)

    def topx_scores(self, papers, published_seen):
        author, seen = self.window_papers(3)
        return core.scores(author, seen, self.p.n, self.topx, self.cuts_topx)


def experiment():
    cases = {}
    for window in (1, 3, 5, 7):
        for per_year in (0.6, 1, 2):
            cases[f"top-X, all evaluators | window {window} | per year {per_year}"] = (
                WindowWorld, S.Levers(topx_share=1.0), "pure counting", base_params(),
                {"window": window, "per_year": per_year})
        cases[f"counting | window {window} | per year -"] = (
            WindowWorld, S.Levers(), "pure counting", base_params(), {"window": window})
        cases[f"top-X, 80% of evaluators, full sorting | window {window} | per year 2"] = (
            WindowWorld, S.Levers(topx_share=0.8, sorting=1.0), "pure counting", base_params(),
            {"window": window, "per_year": 2})
    df = run_cases(cases)
    df[["evaluation", "window", "per_year"]] = df.case.str.split(" \\| ", expand=True)
    return df
