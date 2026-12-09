"""
Extension 1: co-authorship, and how evaluators credit it.

Question: can researchers game evaluation through author lists instead of papers, and does
top-X survive that? (Fanelli & Lariviere 2016 find that output per researcher has grown only
through co-authorship.)

Adds two levers to the grammar:
  researchers  joins         co-authorships taken on other people's papers each year, a practice
                             copied along with papers and care; each costs `join_cost` of a year
  evaluators   credit        how a paper's value is shared among its authors:
                             "full" (every author gets all of it), "fractional" (1 / authors),
                             "lead" (only the identifiable lead contribution counts)

Overrides: write (co-authoring takes time; co-authors are attached to papers at random),
score (credit is shared by the rule), learn (joins are copied). Everything else is the main model.
Review load is unchanged by co-authorship itself: a paper needs the same reviews however many
authors it has. What can change is how many papers get written.
"""

import numpy as np

import core
import strategies as S
from extensions.common import base_params, run_cases


class CreditWorld(S.World):
    def __init__(self, p, rule, levers=S.Levers(), start=50, seed=0, credit="full", join_cost=0.01):
        super().__init__(p, rule, levers, start, seed)
        self.credit, self.join_cost = credit, join_cost
        self.joins = np.clip(self.rng.lognormal(0, 0.3, p.n), 0, None)

    def write(self):
        n_papers, t, free, author, q, seen = core.write_and_judge(
            self.k, self.care, self.skill, self.pp, self.rng, self.judge_sd(),
            extra_time=self.joins * self.join_cost)
        if self.weak_cut is None:
            self.cuts, self.cuts_topx = core.cutoffs(seen, self.rule), core.cutoffs(seen, S.TOPX)
            self.weak_cut = np.quantile(seen, 1 - S.STRONG_SHARE)
        # Each researcher joins about `joins` other papers, chosen at random (not their own).
        n_join = np.floor(self.joins).astype(int) + (self.rng.random(self.p.n) < self.joins % 1)
        joiner = np.repeat(np.arange(self.p.n), n_join)
        paper = self.rng.integers(0, author.size, joiner.size) if author.size else np.zeros(0, int)
        keep = author[paper] != joiner
        self.join_paper, self.joiner = paper[keep], joiner[keep]
        self.n_authors = 1 + np.bincount(self.join_paper, minlength=author.size)
        return {"n_papers": n_papers, "t": t, "free": free, "author": author, "q": q, "seen": seen}

    def shares(self):
        """Credit weight for the lead author of each paper, and for each co-author."""
        if self.credit == "full":
            return np.ones(self.n_authors.size), np.ones(self.join_paper.size)
        if self.credit == "fractional":
            return 1 / self.n_authors, 1 / self.n_authors[self.join_paper]
        return np.ones(self.n_authors.size), np.zeros(self.join_paper.size)    # "lead"

    def expanded(self, papers, value):
        lead_w, co_w = self.shares()
        author = np.r_[papers["author"], self.joiner]
        seen = np.r_[papers["seen"], papers["seen"][self.join_paper]]
        return author, seen, np.r_[value * lead_w, value[self.join_paper] * co_w]

    def counting_scores(self, papers, earns):
        author, seen, value = self.expanded(papers, earns)
        return core.scores(author, seen, self.p.n, self.rule, self.cuts, value)

    def topx_scores(self, papers, published_seen):
        author, seen, value = self.expanded(papers, published_seen)
        return core.scores(author, seen, self.p.n, S.TOPX, self.cuts_topx, value)

    def record(self, papers, standing):
        super().record(papers, standing)
        self.history[-1].update({"authors_per_paper": self.n_authors.mean(), "joins": self.joins.mean()})

    def learn(self, standing, free):
        who, whom = super().learn(standing, free)
        self.joins[who] = np.clip(self.joins[whom] * self.rng.lognormal(0, self.p.copy_noise, who.size), 0, 30)
        return who, whom


def experiment():
    cases = {}
    for cost in (0.005, 0.02):
        for credit in ("full", "fractional", "lead"):
            for label, lev in (("counting", S.Levers()), ("top-X, all evaluators", S.Levers(topx_share=1.0))):
                cases[f"{label} | credit {credit} | join cost {cost}"] = (
                    CreditWorld, lev, "pure counting", base_params(), {"credit": credit, "join_cost": cost})
    df = run_cases(cases, extra=("authors_per_paper", "joins"))
    df[["evaluation", "credit", "join_cost"]] = df.case.str.split(" \\| ", expand=True)
    return df
