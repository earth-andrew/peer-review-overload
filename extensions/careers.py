"""
Extension 4: careers, where practices spread by who is hired and who leaves, not by copying.

Question: the main model's researchers learn by copying better-placed colleagues. Many argue
that norms spread instead by selection: those who rank low leave, and newcomers are trained by,
and take the practice of, those who rank high (Smaldino & McElreath 2016). Does the main result,
that load is stable only if a weak paper earns less than its time, survive when nobody copies
anyone and practice changes only through exit and hiring?

Adds one process, run in place of (or with) copying, in the learning step:
  exit          each year a share `turnover` of researchers leave; the lower their standing,
                the likelier they are to be the ones who leave (`selection` = 0: at random,
                1: strictly the lowest)
  hiring        each leaver is replaced by a newcomer with fresh skill and value of time, who
                takes the practice of a mentor drawn in proportion to standing
Evaluation, writing and reviewing are the main model's; `copying` switches copying on or off.

Overrides: learn only.
"""

import numpy as np

import core
import strategies as S
from extensions.common import base_params, run_cases


class CareerWorld(S.World):
    def __init__(self, p, rule, levers=S.Levers(), start=50, seed=0,
                 turnover=0.05, selection=0.5, copying=False):
        super().__init__(p, rule, levers, start, seed)
        self.turnover, self.selection, self.copying = turnover, selection, copying

    def learn(self, standing, free):
        p, rng = self.p, self.rng
        who = whom = np.zeros(0, int)
        if self.copying:
            who, whom = super().learn(standing, free)
        n_out = rng.binomial(p.n, self.turnover)
        if n_out == 0:
            return who, whom
        # Exit: a mix of the lowest-ranked and of chance.
        risk = self.selection * (1 - standing) + (1 - self.selection) * rng.random(p.n)
        risk[self.committed] = -np.inf                       # committed researchers stay
        leavers = np.argsort(-risk)[:n_out]
        # Hiring: a newcomer trained by a mentor drawn in proportion to standing.
        stay = np.setdiff1d(np.arange(p.n), leavers)
        w = standing[stay] / standing[stay].sum()
        mentors = rng.choice(stay, leavers.size, p=w)
        fresh_skill, _, _, fresh_value = core.start(p, rng)
        self.skill[leavers], self.value[leavers] = fresh_skill[leavers], fresh_value[leavers]
        noise = rng.lognormal(0, p.copy_noise, (2, leavers.size))
        self.k[leavers] = np.clip(self.k[mentors] * noise[0], 1, 1 / self.pp.overhead)
        self.care[leavers] = np.clip(self.care[mentors] * noise[1], 0.05, 1)
        return who, whom


def experiment():
    cases = {}
    for copying in (False, True):
        for selection in (0.25, 0.5, 1.0):
            for label, lev in (("counting", S.Levers()), ("top-X, all evaluators", S.Levers(topx_share=1.0)),
                               ("top-X, 80% of evaluators, full sorting", S.Levers(topx_share=0.8, sorting=1.0))):
                cases[f"{label} | selection {selection} | copying {'on' if copying else 'off'}"] = (
                    CareerWorld, lev, "pure counting", base_params(),
                    {"selection": selection, "copying": copying})
    df = run_cases(cases)
    df[["evaluation", "selection", "copying"]] = df.case.str.split(" \\| ", expand=True)
    return df
