"""
Extension 3: reviewing capacity that is bought with care.

Question: several supply-side proposals add capacity by making each review quicker or
lighter: AI-assisted reviewing, shorter deadlines, lighter "soundness-only" review. In the
main model, capacity is free of side effects. If added capacity also makes reviews noisier,
does it help less, help more, or hurt, and does that depend on how evaluators score papers?

Puts these proposals in the grammar's common currency instead of assuming values for them:
  reviewers    capacity      as in the main model (reviews available, relative to now)
               noise_cost    how much noisier each review gets per unit of capacity added:
                             judge_sd x (1 + noise_cost * (capacity - 1))
noise_cost = 0 is the main model. We sweep it from 0 (capacity from more reviewers, at no cost
in care) to 1 (doubling capacity doubles review noise). We do not claim where any one proposal
sits on that range; we show what each position implies.

Overrides: judge_sd only.
"""

import numpy as np

import strategies as S
from extensions.common import base_params, run_cases


class ReviewWorld(S.World):
    def __init__(self, p, rule, levers=S.Levers(), start=50, seed=0, noise_cost=0.0):
        super().__init__(p, rule, levers, start, seed)
        self.noise_cost = noise_cost

    def judge_sd(self):
        return super().judge_sd() * (1 + self.noise_cost * (self.now.capacity - 1))


def experiment():
    cases = {}
    for rule in ("pure counting", "ERA-style tiers"):
        cases[f"{rule} | no change | capacity 1 | noise cost 0"] = (
            ReviewWorld, S.Levers(), rule, base_params(), {})
        cases[f"{rule} | top-X, all evaluators | capacity 1 | noise cost 0"] = (
            ReviewWorld, S.Levers(topx_share=1.0), rule, base_params(), {})
        for capacity in (1.5, 2.0, 3.0):
            for noise_cost in (0.0, 0.25, 0.5, 1.0):
                cases[f"{rule} | add capacity | capacity {capacity} | noise cost {noise_cost}"] = (
                    ReviewWorld, S.Levers(capacity=capacity), rule, base_params(), {"noise_cost": noise_cost})
        for noise_cost in (0.0, 1.0):
            cases[f"{rule} | top-X plus capacity | capacity 2.0 | noise cost {noise_cost}"] = (
                ReviewWorld, S.Levers(topx_share=1.0, capacity=2.0), rule, base_params(), {"noise_cost": noise_cost})
    df = run_cases(cases)
    df[["rule", "strategy", "capacity", "noise_cost"]] = df.case.str.split(" \\| ", expand=True)
    return df
