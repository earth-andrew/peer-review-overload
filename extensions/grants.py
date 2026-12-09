"""
Extension 5: grants, a second commons judged by funders.

Question: the same logic should hold wherever evaluators count. Funders judge researchers by
the grants they win, and grant review is a commons too (falling success rates are the
stylised fact). Does an applications cap, managed by the funder, play the role top-X plays
for papers? And do grants and papers interact, by competing for the same time?

Adds, with the same grammar as papers:
  researchers  applications  proposals written per year, a practice copied with papers and
                             care; each costs `grant_cost` of a year, taken before papers
  funders      cap           most proposals one researcher may submit per round (a funder rule:
                             the funder is the only outlet, so a cap here does not leak)
               awards        awards per researcher per year (a fixed budget)
  evaluators   grant_weight  weight of grants won in standing, beside papers
A proposal is built like a paper (skill x luck, seen through review noise, but with no
care term); a fixed number of
awards goes to the best proposals, so success rates fall as applications rise. Grant review load is proposals
per researcher x reviews per proposal / willing, reported beside paper load.

Overrides: write (proposal time), score (grants in standing), record, learn (applications copied).
"""

import numpy as np

import core
import strategies as S
from extensions.common import base_params, run_cases


class GrantWorld(S.World):
    def __init__(self, p, rule, levers=S.Levers(), start=50, seed=0,
                 grant_cost=0.05, cap=np.inf, awards=0.2, grant_weight=0.5):
        super().__init__(p, rule, levers, start, seed)
        self.grant_cost, self.cap, self.awards, self.grant_weight = grant_cost, cap, awards, grant_weight
        self.apps = np.clip(self.rng.lognormal(0, 0.3, p.n), 0, None)

    def submitted(self):
        cap = self.cap if self.year >= self.start_year else np.inf
        n = np.floor(self.apps).astype(int) + (self.rng.random(self.p.n) < self.apps % 1)
        return np.minimum(n, cap).astype(int)

    def write(self):
        self.n_apps = self.submitted()
        n_papers, t, free, author, q, seen = core.write_and_judge(
            self.k, self.care, self.skill, self.pp, self.rng, self.judge_sd(),
            extra_time=self.n_apps * self.grant_cost)
        if self.weak_cut is None:
            self.cuts, self.cuts_topx = core.cutoffs(seen, self.rule), core.cutoffs(seen, S.TOPX)
            self.weak_cut = np.quantile(seen, 1 - S.STRONG_SHARE)
        # A fixed number of awards (awards x researchers) goes to the best proposals as seen.
        applicant = np.repeat(np.arange(self.p.n), self.n_apps)
        # Built like a paper: skill x luck of the idea, seen through review noise (no care term).
        luck = self.rng.lognormal(0, self.p.luck_sd, applicant.size)
        seen_prop = self.skill[applicant] * luck * self.rng.lognormal(0, self.judge_sd(), applicant.size)
        n_awards = min(int(round(self.awards * self.p.n)), applicant.size)
        funded = applicant[np.argsort(-seen_prop)[:n_awards]]
        self.wins = np.bincount(funded, minlength=self.p.n)
        self.success = n_awards / max(applicant.size, 1)
        return {"n_papers": n_papers, "t": t, "free": free, "author": author, "q": q, "seen": seen}

    def score(self, papers, earns, published_seen):
        paper_standing = super().score(papers, earns, published_seen)
        return ((1 - self.grant_weight) * paper_standing
                + self.grant_weight * S.percentile(self.wins.astype(float), self.rng))

    def record(self, papers, standing):
        super().record(papers, standing)
        self.history[-1].update({
            "applications": self.n_apps.mean(), "success_rate": self.success,
            "grant_load": self.p.reviews_per_paper * self.n_apps.mean() / self.p.willing})

    def learn(self, standing, free):
        who, whom = super().learn(standing, free)
        self.apps[who] = np.clip(self.apps[whom] * self.rng.lognormal(0, self.p.copy_noise, who.size), 0, 20)
        return who, whom


def experiment():
    cases = {}
    for grant_weight in (0.25, 0.5, 0.8):
        for grant_cost in (0.02, 0.1):
            for cap in (np.inf, 1):
                for label, lev in (("papers counted", S.Levers()), ("papers top-X", S.Levers(topx_share=1.0))):
                    cases[f"{label} | grant weight {grant_weight} | grant cost {grant_cost} | grant cap {cap}"] = (
                        GrantWorld, lev, "pure counting", base_params(),
                        {"cap": cap, "grant_cost": grant_cost, "grant_weight": grant_weight})
    df = run_cases(cases, extra=("applications", "success_rate", "grant_load"))
    df[["papers", "grant_weight", "grant_cost", "grant_cap"]] = df.case.str.split(" \\| ", expand=True)
    return df
