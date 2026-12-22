"""
One harness for every strategy that comes up in the discussion of peer-review overload.

Every strategy is described in the same grammar: a change to one or more of eight
levers, held by four kinds of actor. A strategy that cannot be described this way is
not modelled (and the paper says so), because it would need a bespoke mechanism and
could not be compared fairly with the rest.

  Evaluators (who judge careers)
    topx_share     share of what matters to a career judged by top-X; the rest by the
                   baseline rule (counting)
    sorting        how far researchers can steer themselves to evaluators who still count:
                   0, everyone faces the same mix; 1, the most prolific are judged only by
                   counting evaluators, as far as those evaluators have room (their share
                   of positions, which cannot grow)
    reading        share of evaluators who read published reviews and give a visibly
                   weak paper nothing
  Outlets (journals and publishers)
    gated          share of outlet slots that reject weak papers
    revealing      share of outlet slots that publish their reviews or assessments
    entry          how far outlets that neither reject nor reveal can grow to take the
                   papers authors steer to them (inf: they take all comers)
  Reviewers
    capacity       reviewing capacity relative to the papers needing review: willing
                   reviews per researcher divided by reviews needed per paper (pay,
                   credit, AI help, more reviewers, reviews that travel with a paper and
                   desk rejection all act here, and only here)
  Researchers
    paper_cost     the fixed time cost of a paper (fees, reviewing for one's own
                   papers, AI writing help all act here)
    committed      share of researchers who hold to X papers a year and never copy

Weak and strong mean what they mean everywhere in the core: a paper is strong if its
seen quality is in the top 20% of papers in year 0, and weak otherwise. Authors judge
their own papers as accurately as evaluators do, and send the ones they think weak
where they are least exposed: outlets that neither reject nor reveal, then outlets
that reveal, then outlets that reject. A weak paper in a gated outlet is rejected and
earns nothing; in a revealing outlet it earns (1 - reading) of what the baseline rule
gives it.

The baseline world: half of outlet slots are gated, none reveal, and outlets that do
neither take all comers, so every paper finds a home; the same as the core's counting
world. Everything else is the core model (core.py), with reviews getting noisier when
reviewers are overloaded.

Every strategy starts at year 50 from the same history, runs to year 300, 3 seeds, in
two baseline worlds (pure counting; ERA-style tiers, where every published paper earns
something and the weakest earn a quarter of the best), at several strengths.

    python strategies.py      # writes results/strategies.csv and results/fig_strategies.png
"""

from dataclasses import dataclass, replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import core

X = 2
TOPX = core.FRAMEWORKS["Top-X (best X by quality)"]
BASELINES = {"pure counting": core.FRAMEWORKS["Pure count"],
             "ERA-style tiers": core.FRAMEWORKS["ERA tiers (A* 4, A 3, B 2, C 1)"]}
STRONG_SHARE = 0.2


@dataclass(frozen=True)
class Levers:
    topx_share: float = 0.0
    sorting: float = 0.0
    reading: float = 0.0
    gated: float = 0.5
    revealing: float = 0.0
    entry: float = np.inf
    capacity: float = 1.0
    paper_cost: float = 1.0
    committed: float = 0.0


def percentile(score, rng):
    return (np.argsort(np.argsort(score + rng.normal(0, 1e-9, score.size))) + 0.5) / score.size


def route(thinks_weak, levers, rng):
    """Outlet type of each paper: 0 neither gates nor reveals, 1 reveals, 2 gates, 3 both.
    Authors steer papers they think weak to the least exposed outlets with room; the
    rest fill what is left at random."""
    g, r = levers.gated, levers.revealing
    share = np.array([(1 - g) * (1 - r), (1 - g) * r, g * (1 - r), g * r])
    n = thinks_weak.size
    room = share * n
    if share[0] > 0:  # outlets that neither gate nor reveal can grow by `entry` (once all adopt, none are left)
        room[0] = n if np.isinf(levers.entry) else min(n, room[0] * levers.entry)
    room = np.floor(room).astype(int)
    kind = np.full(n, -1)
    weak = rng.permutation(np.flatnonzero(thinks_weak))      # steered first, least exposed outlet first
    steered = np.repeat(np.arange(4), room)[:weak.size]
    kind[weak[:steered.size]] = steered
    left = room - np.bincount(steered, minlength=4)
    rest = rng.permutation(np.flatnonzero(kind < 0))         # everything else at random into what is left
    slots = rng.permutation(np.repeat(np.arange(4), left))
    kind[rest[:slots.size]] = slots[:rest.size]
    kind[kind < 0] = 2                                       # no room anywhere: rejected
    return kind


class World:
    """The model, one year at a time, in five steps: write, publish, score, record, learn.
    Extensions (extensions/) subclass this and override exactly one step, so that every
    extension is the main model plus one stated change."""

    alt_rule = TOPX   # the rule that evaluators not counting papers use (topx_share of them)

    def __init__(self, p, base_rule, levers=Levers(), start=50, seed=0):
        self.p, self.rule, self.levers, self.start_year = p, base_rule, levers, start
        self.rng = np.random.default_rng(seed)
        self.skill, self.k, self.care, self.value = core.start(p, self.rng)
        self.committed = np.zeros(p.n, bool)
        self.cuts = self.cuts_topx = self.weak_cut = None
        self.now, self.load, self.history = Levers(), 0.0, []

    def run(self):
        for year in range(self.p.years):
            self.year = year
            if year == self.start_year:
                self.begin_intervention()
            self.pp = replace(self.p, willing=self.p.willing * self.now.capacity,
                              overhead=self.p.overhead * self.now.paper_cost)
            papers = self.write()
            earns, published_seen = self.publish(papers)
            standing = self.score(papers, earns, published_seen)
            self.record(papers, standing)
            self.learn(standing, papers["free"])
        return pd.DataFrame(self.history)

    def begin_intervention(self):
        self.now = self.levers
        self.committed = self.rng.random(self.p.n) < self.levers.committed
        self.k[self.committed] = X

    def judge_sd(self):
        """Reviews get noisier when last year's load exceeded what reviewers were willing to do."""
        return self.pp.judge_sd * (1 + self.pp.overload_noise * max(self.load - 1, 0))

    def write(self):
        n_papers, t, free, author, q, seen = core.write_and_judge(
            self.k, self.care, self.skill, self.pp, self.rng, self.judge_sd())
        if self.weak_cut is None:
            self.cuts, self.cuts_topx = core.cutoffs(seen, self.rule), core.cutoffs(seen, self.alt_rule)
            self.weak_cut = np.quantile(seen, 1 - STRONG_SHARE)
        return {"n_papers": n_papers, "t": t, "free": free, "author": author, "q": q, "seen": seen}

    def publish(self, papers):
        """Route each paper to an outlet; what it earns under the baseline rule, and its quality as
        top-X evaluators see it (nothing, if it was rejected)."""
        q, seen = papers["q"], papers["seen"]
        weak = seen < self.weak_cut
        thinks_weak = q * self.rng.lognormal(0, self.pp.judge_sd, q.size) < self.weak_cut
        kind = route(thinks_weak, self.now, self.rng)
        earns = core.paper_values(seen, self.rule, self.cuts)
        earns = np.where(weak & (kind >= 2), 0.0, earns)                            # rejected
        earns = np.where(weak & (kind == 1), earns * (1 - self.now.reading), earns)  # published, visibly weak
        return earns, np.where(weak & (kind >= 2), 0.0, seen)

    def counting_scores(self, papers, earns):
        return core.scores(papers["author"], papers["seen"], self.p.n, self.rule, self.cuts, earns)

    def topx_scores(self, papers, published_seen):
        return core.scores(papers["author"], published_seen, self.p.n, self.alt_rule, self.cuts_topx)

    def score(self, papers, earns, published_seen):
        """Each researcher's standing: their rank under counting, blended with their rank under top-X
        by the share of evaluators using it (and, with sorting, by which evaluators they end up with)."""
        counted = percentile(self.counting_scores(papers, earns), self.rng)
        if self.now.topx_share <= 0:
            return counted
        n_counting = int(round((1 - self.now.topx_share) * self.p.n))  # positions with counting evaluators
        sorted_w = np.ones(self.p.n)
        sorted_w[np.argsort(-counted)[:n_counting]] = 0.0
        w = (1 - self.now.sorting) * self.now.topx_share + self.now.sorting * sorted_w
        return (1 - w) * counted + w * percentile(self.topx_scores(papers, published_seen), self.rng)

    def record(self, papers, standing):
        self.load = self.pp.reviews_per_paper * papers["n_papers"].mean() / self.pp.willing
        c = self.committed
        self.history.append({
            "year": self.year, "papers": papers["n_papers"].mean(), "review_load": self.load,
            "free_time": papers["free"].mean(),
            "knowledge": (papers["q"] ** self.p.knowledge_exponent).sum() / self.p.n,
            "quality_per_paper": papers["q"].mean() if papers["q"].size else np.nan,
            "committed_standing": standing[c].mean() / max(standing.mean(), 1e-9) if c.any() else np.nan})

    def learn(self, standing, free):
        """Copy a colleague's practice if, by one's own value of time, their standing and free
        time beat one's own."""
        p, rng = self.p, self.rng
        learners = np.flatnonzero((rng.random(p.n) < p.learn) & ~self.committed)
        peers = rng.integers(0, p.n, learners.size)
        gain = standing[peers] - standing[learners] + self.value[learners] * (free[peers] - free[learners])
        copy = rng.random(learners.size) < gain
        who, whom = learners[copy], peers[copy]
        self.k[who] = np.clip(self.k[whom] * rng.lognormal(0, p.copy_noise, who.size), 1, 1 / self.pp.overhead)
        self.care[who] = np.clip(self.care[whom] * rng.lognormal(0, p.copy_noise, who.size), 0.05, 1)
        return who, whom


def simulate(p, base_rule, levers=Levers(), start=50, seed=0, world=World):
    return world(p, base_rule, levers, start, seed).run()


# Every strategy from the discussion, as lever settings at several strengths.
# (label, strength) -> Levers. Strengths span the plausible range; none is asserted.
def strategies():
    s = {}
    for c in (1.25, 1.5, 2.0, 3.0):
        s[("Add reviewing capacity (pay, credit, AI help, more reviewers, portable reviews, desk rejection)",
           f"capacity x{c}")] = Levers(capacity=c)
    for c in (0.5, 1.5, 2.0, 3.0):
        s[("Change the time cost of a paper (review-for-your-own; AI writing halves it)",
           f"cost x{c}")] = Levers(paper_cost=c)
    for f in (0.1, 0.2, 0.4, 0.6):
        s[("Publish less by personal restraint", f"{f:.0%} committed")] = Levers(committed=f)
    s[("Reference: outlets that take any paper cannot grow", "50% gated, entry x1")] = Levers(entry=1.0)
    for e in (2.0, 1.0):
        for g in (0.5, 0.7, 0.9):
            s[("Reform publishers (fewer outlets that take any paper)",
               f"{g:.0%} gated, entry x{e:g}")] = Levers(gated=g, entry=e)
    for e in (np.inf, 1.0):
        for rd in (0.5, 1.0):
            for r in (0.4, 0.8, 1.0):
                s[("Open review", f"{r:.0%} reveal, {rd:.0%} read, entry {'free' if np.isinf(e) else 'x1'}")] = \
                    Levers(revealing=r, reading=rd, entry=e)
    for e in (np.inf, 1.0):
        for rd in (0.0, 0.5, 1.0):
            s[("Publish, then curate (gated outlets drop the gate and publish assessments)",
               f"{rd:.0%} read, entry {'free' if np.isinf(e) else 'x1'}")] = \
                Levers(gated=0.0, revealing=0.5, reading=rd, entry=e)
    for share in (0.2, 0.4, 0.6, 0.8, 1.0):
        s[("Judge best work (top-X), by evaluators", f"{share:.0%} of evaluators")] = Levers(topx_share=share)
    return s


SEEDS = range(10)
LAST = 50


def outcomes(args):
    """Run one case over seeds: the seed-averaged outcomes, plus each seed's own final load."""
    p, rule, levers, seeds = args
    hs = [simulate(p, rule, levers, seed=s) for s in seeds]
    load = np.mean([h.review_load.values for h in hs], axis=0)
    return {"load_end": load[-LAST:].mean(),
            "trend_per_century": 100 * np.polyfit(np.arange(100), load[-100:], 1)[0],
            "papers_end": np.mean([h.papers.values[-LAST:].mean() for h in hs]),
            "knowledge_end": np.mean([h.knowledge.values[-LAST:].mean() for h in hs]),
            "free_time_end": np.mean([h.free_time.values[-LAST:].mean() for h in hs]),
            "committed_standing": np.mean([h.committed_standing.values[-LAST:].mean() for h in hs]),
            "seed_loads": [h.review_load.values[-LAST:].mean() for h in hs]}


def run_cases(labels, args, pool):
    """Rows of labels joined to outcomes; each seed's load kept as load_seed_0, load_seed_1, ..."""
    rows = []
    for label, out in zip(labels, pool.map(outcomes, args)):
        loads = out.pop("seed_loads")
        rows.append({**label, **out, "load_min": min(loads), "load_max": max(loads),
                     **{f"load_seed_{i}": v for i, v in enumerate(loads)}})
    return pd.DataFrame(rows)


def run(pool, years=300, seeds=SEEDS):
    p = core.Core(years=years, overload_noise=1.0)
    cases = {("No change", "-"): Levers(), **strategies()}
    labels = [{"world": w, "strategy": n, "strength": st} for w in BASELINES for (n, st) in cases]
    args = [(p, BASELINES[w], lev, seeds) for w in BASELINES for lev in cases.values()]
    return run_cases(labels, args, pool)


def leakage(pool, shares=(0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0), seeds=SEEDS, years=300):
    """Point against non-point sources. The same adoption share, three degrees of leakage for
    each actor: evaluators (researchers sort toward counting evaluators, whose positions cannot
    grow) and outlets (authors steer weak papers to outlets that do neither, which can grow)."""
    p = core.Core(years=years, overload_noise=1.0)
    rule = BASELINES["pure counting"]
    families = {
        "Top-X by evaluators": lambda a, k: Levers(topx_share=a, sorting=k),
        "Open review by outlets (all evaluators read)": lambda a, k: Levers(revealing=a, reading=1.0, entry=k),
        "Publisher reform (outlets reject weak papers)": lambda a, k: Levers(gated=0.5 + 0.5 * a, entry=k),
    }
    leaks = {"Top-X by evaluators": [("no sorting", 0.0), ("half sorting", 0.5), ("full sorting", 1.0)],
             "Open review by outlets (all evaluators read)": [("no growth", 1.0), ("can double", 2.0), ("free entry", np.inf)],
             "Publisher reform (outlets reject weak papers)": [("no growth", 1.0), ("can double", 2.0), ("free entry", np.inf)]}
    labels, args = [], []
    for fam, make in families.items():
        for leak_name, k in leaks[fam]:
            for a in shares:
                labels.append({"strategy": fam, "leakage": leak_name, "adoption": a})
                args.append((p, rule, make(a, k), seeds))
    return run_cases(labels, args, pool)


def costs(pool, seeds=SEEDS, years=300):
    """Sensitivity to the economics of a paper: its fixed time cost (AI makes it cheaper), how much
    effort improves it (alpha; 0 = execution free), and how much people value their own time."""
    rule = BASELINES["pure counting"]
    cases = {"No change": Levers(), "Reviewing capacity x2": Levers(capacity=2.0),
             "Restraint, 40% committed": Levers(committed=0.4),
             "Publisher reform, 90% gated, no growth": Levers(gated=0.9, entry=1.0),
             "Open review, 80% reveal, all read, no growth": Levers(revealing=0.8, reading=1.0, entry=1.0),
             "Top-X, 80% of evaluators": Levers(topx_share=0.8),
             "Top-X, 100% of evaluators": Levers(topx_share=1.0)}
    labels, args = [], []
    for overhead in (0.025, 0.05, 0.1):
        for alpha in (0.0, 0.2, 0.5):
            for value in (0.5, 1.0, 2.0):
                p = core.Core(years=years, overload_noise=1.0, overhead=overhead, alpha=alpha, value_of_time=value)
                for name, lev in cases.items():
                    labels.append({"overhead": overhead, "alpha": alpha, "value_of_time": value, "strategy": name})
                    args.append((p, rule, lev, seeds))
    return run_cases(labels, args, pool)


def figure(df, path="results/fig_strategies.png"):
    """One panel per strategy: review load at the end, at each strength. Bars are pure
    counting, ticks ERA-style tiers. A bar is dark if load is still rising (more than
    0.1 per century), light if it has stopped."""
    names = [n for n in dict.fromkeys(df.strategy) if n not in ("No change",)
             and not n.startswith("Reference")]
    fig, axes = plt.subplots(len(names), 1, figsize=(9, 2.1 * len(names)), sharex=True)
    none = df[df.strategy == "No change"].set_index("world").load_end
    for ax, name in zip(axes, names):
        d = df[df.strategy == name]
        pure, era = d[d.world == "pure counting"], d[d.world == "ERA-style tiers"].set_index("strength")
        rising = (pure.trend_per_century > 0.1).values
        frozen = pure.strength.str.contains("entry x1").values   # only if outlets that take any paper cannot grow
        colour = np.where(frozen, np.where(rising, "#9a9a9a", "#d2d2d2"), np.where(rising, "#257de0", "#9cc3f0"))
        y = np.arange(len(pure))
        ax.barh(y, pure.load_end, color=colour, height=0.7)
        ax.scatter(era.loc[pure.strength, "load_end"], y, marker="|", s=120, color="black", zorder=3)
        ax.set_yticks(y, pure.strength, fontsize=8)
        ax.axvline(1, color="black", lw=1, ls="--")
        ax.axvline(none["pure counting"], color="#606060", lw=1, ls=":")
        ax.set_title(name, loc="left", fontsize=9)
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("review load in years 250-299 (1 = capacity; dotted: no change, pure counting)")
    fig.suptitle("Every strategy in one grammar. Dark: load still rising; light: stopped. Grey: only if outlets\n"
                 "that take any paper cannot grow (entry x1), which by itself cuts load to 2.1. "
                 "Bars pure counting, ticks ERA-style tiers.", fontsize=10, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=300)


def leakage_figure(df, path="results/fig_leakage.png"):
    """Point and non-point sources (lines: means over seeds; a band on each side: range across seeds). Left: evaluators, whose counting positions cannot grow, with
    researchers sorting toward them to three degrees. Right: outlets, with outlets that take any
    paper growing to three degrees; free entry is the realistic case, and no growth (grey) holds
    only if such outlets can be stopped from growing, which by itself cuts load."""
    fig, (ev, out) = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    none = df[(df.adoption == 0) & (df.strategy == "Top-X by evaluators")].load_end.mean()
    for ax in (ev, out):
        ax.axhline(1, color="black", lw=1, ls="--")
        ax.axhline(none, color="#909090", lw=1, ls=":")
        ax.set_xlabel("share of evaluators (left) or outlets (right) adopting")
        ax.spines[["top", "right"]].set_visible(False)
    ev.text(0.01, 1.05, "reviewers at capacity", fontsize=8.5)
    ev.text(0.01, none + 0.06, "no reform", fontsize=8.5, color="#606060")

    d = df[df.strategy == "Top-X by evaluators"]
    for leak, shade in (("no sorting", "#0b4f9c"), ("half sorting", "#257de0"), ("full sorting", "#8bbcf2")):
        g = d[d.leakage == leak]
        if leak == "no sorting":   # one band is enough to show the spread across seeds
            ev.fill_between(g.adoption, g.load_min, g.load_max, color=shade, alpha=0.12, lw=0)
        ev.plot(g.adoption, g.load_end, color=shade, lw=2.2, marker="o", ms=4, label=f"top-X, {leak}")
    ev.set_title("Evaluators: a point source\nresearchers can sort toward count-based evaluators, "
                 "but those positions cannot grow", loc="left", fontsize=10)
    ev.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    ev.set_ylabel("review load, years 250-299 (1 = capacity)")

    colours = {"Open review by outlets (all evaluators read)": "#f47230",
               "Publisher reform (outlets reject weak papers)": "#00a383"}
    short = {"Open review by outlets (all evaluators read)": "open review (all evaluators read)",
             "Publisher reform (outlets reject weak papers)": "publisher reform"}
    for name, colour in colours.items():
        d = df[df.strategy == name]
        for leak, ls, lw in (("free entry", "-", 2.4), ("can double", "--", 1.6)):
            g = d[d.leakage == leak]
            if leak == "free entry" and name.startswith("Open"):   # spread across seeds, as on the left
                out.fill_between(g.adoption, g.load_min, g.load_max, color=colour, alpha=0.12, lw=0)
            out.plot(g.adoption, g.load_end, color=colour, ls=ls, lw=lw, marker="o", ms=4,
                     label=f"{short[name]}, outlets {leak if leak != 'free entry' else 'enter freely'}")
        g = d[d.leakage == "no growth"]
        out.plot(g.adoption, g.load_end, color="#b8b8b8", ls="-", lw=1.2, marker=".", ms=4,
                 label="either, if outlets that take any paper\ncould be stopped from growing" if name.startswith("Open") else None)
    out.set_title("Outlets: a non-point source\nauthors steer weak papers to outlets that take any paper, "
                  "and those can grow", loc="left", fontsize=10)
    out.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=300)


if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool() as pool:
        df = run(pool)
        df.to_csv("results/strategies.csv", index=False)
        figure(df)
        lk = leakage(pool)
        lk.to_csv("results/strategies_leakage.csv", index=False)
        leakage_figure(lk)
        costs(pool).to_csv("results/strategies_costs.csv", index=False)
