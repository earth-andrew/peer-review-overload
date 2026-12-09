"""
The core model: how the way researchers are evaluated drives the volume of
papers, and with it the load on peer review.

Five rules.

1. Practice.  Each researcher has a practice they copy from others: k, papers
              written a year, and u, the share of their available time they put
              into those papers (care). The rest of the year is their own.
2. Time.      A year has one unit of time. Each paper costs a fixed overhead c and
              reviewing others' papers costs h per review. Of what is left,
              a share u goes into one's papers, split evenly:
                  t = u (1 - c k - h R) / k,    free time = (1 - u)(1 - c k - h R).
3. Quality.   Each year brings a stream of ideas of varying promise; researchers
              write up their best k. A paper's quality is
                  q = s i t^alpha e     (skill, idea, time per paper, luck),
              and evaluators see it with noise.
4. Reviewing. Every paper needs r reviews; each researcher will do w a year.
              Load = demand / willing supply = r k_mean / w. Everyone does an
              equal share of the reviews actually needed, R = r k_mean.
5. Selection. Evaluators score each researcher by one rule (below). Each year
              some researchers look at a random colleague and copy their
              practice if it would leave them better off by their own lights:
              the colleague's career standing plus the colleague's free time,
              valued at the learner's own value of time (lambda, which differs
              between people). The further ahead, the likelier the copy.

With lambda = 0 nobody values their own time, everyone puts all of it into
papers (u = 1), and with ideas of equal promise this is the earlier version
of the model, in which more papers mean less time for each.

Researchers behave the same way under every evaluation rule. Only the score
changes, and every rule is a setting of one function:

    score = sum (or mean) over a researcher's best m papers of the points
            each paper earns for the quality band it falls in.

`best` (m) is the count dimension: all papers, or only the best few.
`bands` is the quality dimension: flat points, tiers, or quality itself.
Band cutoffs are set from the quality of papers in year 0 and then held fixed
(absolute standards, as in the REF's star definitions), or reset each year to
the same shares of current papers (relative standards, as in the Norwegian
level-2 share).

Everything else in the full model (journals, funding, careers, reviewer
markets, co-authorship) is left out here.

    python core.py          # writes results/core_*.csv
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Rule:
    best: int | None = None     # papers that count; None = all of them
    bands: tuple = ((1.0, 1.0),)  # (share of papers at or above this band, points), best band first
    by_quality: bool = False    # a paper earns its seen quality instead of band points
    average: bool = False       # score is the mean over counted papers, not the sum


# Evaluation frameworks, from pure counting to pure quality. Band shares follow
# each framework's own definitions where it has them; points are illustrative.
FRAMEWORKS = {
    # every paper counts
    "Pure count": Rule(),
    "Count, approved outlets only": Rule(bands=((0.8, 1),)),
    "Norwegian points (level 2 = 3, level 1 = 1)": Rule(bands=((0.2, 3), (0.8, 1))),
    "ERA tiers (A* 4, A 3, B 2, C 1)": Rule(bands=((0.05, 4), (0.2, 3), (0.5, 2), (1.0, 1))),
    "REF weights, uncapped (4* 4, 3* 1)": Rule(bands=((0.3, 4), (0.75, 1))),
    "Cash per paper (steep tiers)": Rule(bands=((0.05, 40), (0.25, 4), (0.5, 1), (1.0, 0.5))),
    "Sum of quality (e.g. total citations)": Rule(by_quality=True),
    # only the best X count
    "Best X, any paper (cap without quality)": Rule(best=2),
    "REF-style, best X (4* 4, 3* 1)": Rule(best=2, bands=((0.3, 4), (0.75, 1))),
    "Best X, tiers (ERA points)": Rule(best=2, bands=((0.05, 4), (0.2, 3), (0.5, 2), (1.0, 1))),
    "Top-X (best X by quality)": Rule(best=2, by_quality=True),
    # quality alone, volume penalised
    "Mean quality of all papers": Rule(by_quality=True, average=True),
}


@dataclass(frozen=True)
class Core:
    n: int = 1000
    years: int = 150
    rule: Rule = FRAMEWORKS["Pure count"]
    standards: str = "fixed"        # band cutoffs "fixed" at year 0, or "relative" each year
    alpha: float = 0.5              # returns to time spent on a paper
    overhead: float = 0.05          # fixed time cost of a paper
    min_time: float = 0.01          # below this, time per paper cannot fall
    reviews_per_paper: int = 2
    willing: float = 8.0            # reviews a researcher will do a year
    time_per_review: float = 0.01
    skill_sd: float = 0.4
    luck_sd: float = 0.5
    judge_sd: float = 0.3           # evaluators' noise in judging quality
    learn: float = 0.2              # share of researchers comparing with a peer each year
    copy_noise: float = 0.05
    knowledge_exponent: float = 1.5
    overload_noise: float = 1.0     # rise in judging noise per unit of load above capacity (rushed reviews)
    max_papers: float = 20          # most papers a researcher may submit a year (a submission cap)
    reciprocity: bool = False       # each researcher reviews for their own papers, not an equal share
    value_of_time: float = 1.0      # mean lambda: a whole free year, in units of the full range of career standing
    value_sd: float = 0.5           # spread of lambda between people (lognormal)
    ideas_per_year: int = 20        # ideas a researcher has each year, written up best first
    idea_sd: float = 0.5            # spread in ideas' promise (lognormal); 0 = all ideas alike
    # an intervention: from change_year on, these settings replace the ones above,
    # e.g. change=(("willing", 12.0),) or change=(("rule", FRAMEWORKS["Top-X (best X by quality)"]),)
    change_year: int = -1
    change: tuple = ()


def cutoffs(seen, rule):
    """Seen quality needed for each band: the band's share of papers lies at or above it."""
    return np.array([np.quantile(seen, 1 - share) if share < 1 else 0.0 for share, _ in rule.bands])


def paper_values(seen, rule, cuts):
    """What each paper earns its author: its seen quality, or the points of its band."""
    if rule.by_quality:
        return seen
    points = np.array([pts for _, pts in rule.bands] + [0.0])
    return points[np.argmax(seen[:, None] >= np.r_[cuts, -np.inf][None, :], axis=1)]


def scores(author, seen, n, rule, cuts, value=None):
    """Each researcher's score: what their best `rule.best` papers earn. Pass `value` to
    override what each paper earns."""
    if value is None:
        value = paper_values(seen, rule, cuts)
    order = np.lexsort((-value, author))              # by researcher, best paper first
    a, v = author[order], value[order]
    rank = np.arange(a.size) - np.searchsorted(a, a)  # 0 for each researcher's best paper
    keep = rank < (rule.best or a.size)
    total = np.bincount(a[keep], v[keep], minlength=n)
    if rule.average:
        return total / np.maximum(np.bincount(a[keep], minlength=n), 1)
    return total


def write_and_judge(k, care, skill, p, rng, judge_sd, reviewing=None, extra_time=0.0):
    """One year of writing: papers per researcher, time per paper, free time, and the
    true and seen quality of each paper. Reviewing is an equal share of all reviews
    needed, or under reciprocity the reviews one's own papers need; pass it to hold
    it fixed instead. extra_time is other time each researcher spends (an extension's:
    co-authoring, grant writing), taken before what is left goes to papers."""
    n_papers = np.minimum(np.floor(k).astype(int) + (rng.random(k.size) < k % 1), p.ideas_per_year)
    if reviewing is None:
        reviewing = p.reviews_per_paper * (n_papers if p.reciprocity else n_papers.mean())
    available = np.maximum(1 - p.overhead * n_papers - p.time_per_review * reviewing - extra_time, 0)
    t = np.maximum(care * available / np.maximum(n_papers, 1), p.min_time)
    free = (1 - care) * available
    author = np.repeat(np.arange(k.size), n_papers)
    idea = 1.0
    if p.idea_sd > 0:  # each researcher's ideas this year, best first; paper j uses idea j
        ideas = -np.sort(-rng.lognormal(0, p.idea_sd, (k.size, p.ideas_per_year)), axis=1)
        idea = ideas[author, np.arange(author.size) - np.repeat(np.cumsum(n_papers) - n_papers, n_papers)]
    q = skill[author] * idea * t[author] ** p.alpha * rng.lognormal(0, p.luck_sd, author.size)
    seen = q * rng.lognormal(0, judge_sd, q.size)
    return n_papers, t, free, author, q, seen


def start(p, rng):
    """Skill, value of time and starting practice. Everyone starts by putting all their
    time into papers; those who value their time can then learn to keep some back."""
    skill = rng.lognormal(0, p.skill_sd, p.n)
    k = np.clip(rng.lognormal(np.log(2), 0.3, p.n), 1, None)
    care = np.ones(p.n)
    value = np.zeros(p.n)
    if p.value_of_time > 0:
        value = p.value_of_time * rng.lognormal(-p.value_sd ** 2 / 2, p.value_sd, p.n)
    return skill, k, care, value


def payoff_curves(p=Core(), ks=np.arange(1, 12.5, 0.5), seed=0, reps=4000):
    """Expected score of a median-skill researcher against their habit, while everyone
    else keeps the starting habits and band cutoffs stay at their starting values."""
    rng = np.random.default_rng(seed)
    skill, k0, care0, _ = start(p, rng)
    reviewing = p.reviews_per_paper * k0.mean()
    *_, seen0 = write_and_judge(k0, care0, skill, p, rng, p.judge_sd, reviewing)
    rows = []
    for name, rule in FRAMEWORKS.items():
        cuts = cutoffs(seen0, rule)
        for k in ks:
            *_, author, _, seen = write_and_judge(np.full(reps, k), np.ones(reps), np.ones(reps), p,
                                                  rng, p.judge_sd, reviewing)
            rows.append({"framework": name, "k": k, "score": scores(author, seen, reps, rule, cuts).mean()})
    df = pd.DataFrame(rows)
    df["relative"] = df.score / df.groupby("framework").score.transform("max")
    return df


def simulate(p: Core, seed=0):
    rng = np.random.default_rng(seed)
    skill, k, care, value = start(p, rng)
    now, fixed_cuts, load = p, {}, 0.0
    history = []
    for year in range(p.years):
        if year == p.change_year:
            now = replace(p, **dict(p.change))
            k = np.minimum(k, now.max_papers)

        # Rules 1 to 4: write, review, judge. Reviews get noisier when last year's load
        # exceeded what reviewers were willing to do.
        judge_sd = now.judge_sd * (1 + now.overload_noise * max(load - 1, 0))
        n_papers, t, free, author, q, seen = write_and_judge(k, care, skill, now, rng, judge_sd)
        if now.standards == "relative":
            cuts = cutoffs(seen, now.rule)
        else:
            cuts = fixed_cuts.setdefault(now.rule, cutoffs(seen, now.rule))
        score = scores(author, seen, p.n, now.rule, cuts)
        load = now.reviews_per_paper * n_papers.mean() / now.willing

        history.append({"year": year, "papers": n_papers.mean(), "review_load": load,
                        "judge_sd": judge_sd, "care": care.mean(), "free_time": free.mean(),
                        "time_per_paper": np.average(t, weights=np.maximum(n_papers, 1)),
                        "knowledge": (q ** p.knowledge_exponent).sum() / p.n})

        # Rule 5: copy a colleague's practice if, by one's own value of time, their
        # standing and free time beat one's own.
        pct = (np.argsort(np.argsort(score + rng.normal(0, 1e-9, p.n))) + 0.5) / p.n
        learners = np.flatnonzero(rng.random(p.n) < p.learn)
        peers = rng.integers(0, p.n, learners.size)
        gain = pct[peers] - pct[learners] + value[learners] * (free[peers] - free[learners])
        copy = rng.random(learners.size) < gain
        who, whom = learners[copy], peers[copy]
        k[who] = np.clip(k[whom] * rng.lognormal(0, p.copy_noise, who.size), 1,
                         min(1 / now.overhead, now.max_papers))
        if p.value_of_time > 0:
            care[who] = np.clip(care[whom] * rng.lognormal(0, p.copy_noise, who.size), 0.05, 1)
    return pd.DataFrame(history)


def frameworks(base=Core(years=300), seeds=range(10), last=50):
    """Every framework under one setting: habits, load (with its trend over the last century and
    its range across seeds) and knowledge in the final years."""
    rows = []
    for name, rule in FRAMEWORKS.items():
        hs = [simulate(replace(base, rule=rule), s) for s in seeds]
        load = np.mean([h.review_load.values for h in hs], axis=0)
        seed_loads = [h.review_load.values[-last:].mean() for h in hs]
        rows.append({"framework": name, "papers": np.mean([h.papers.values[-last:].mean() for h in hs]),
                     "review_load": load[-last:].mean(), "load_min": min(seed_loads), "load_max": max(seed_loads),
                     "trend_per_century": 100 * np.polyfit(np.arange(100), load[-100:], 1)[0],
                     "knowledge": np.mean([h.knowledge.values[-last:].mean() for h in hs])})
    df = pd.DataFrame(rows).set_index("framework")
    df["knowledge_vs_count"] = df.knowledge / df.loc["Pure count", "knowledge"]
    return df


def frameworks_map(base=Core(years=300), seeds=range(10), last=50,
                   weak_worth=(0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0), bests=(None, 4, 2)):
    """The two dimensions on their own: what a weak paper is worth next to a strong one
    (strong = top 20% of papers), against how many papers count. Review load at the end."""
    rows = []
    for w in weak_worth:
        for best in bests:
            rule = Rule(best=best, bands=((0.2, 1.0), (1.0, w)))
            load = np.mean([simulate(replace(base, rule=rule), s).review_load.iloc[-last:].mean()
                            for s in seeds])
            rows.append({"weak_paper_worth": w, "papers_that_count": best or "all", "review_load": load})
    return pd.DataFrame(rows)


def proposals(base):
    """The reforms people propose (from the Bluesky study), each a change of settings from
    year 50, grouped by how it acts on overload."""
    topx = FRAMEWORKS["Top-X (best X by quality)"]
    return {
        ("none", "No change"): (),
        ("adds supply", "Pay reviewers"): (("willing", base.willing * 1.5),),
        ("adds supply", "Credit for reviewing"): (("willing", base.willing * 1.2),),
        ("adds supply", "AI-assisted review"): (("time_per_review", base.time_per_review * 0.5),
                                                ("willing", base.willing * 1.25)),
        ("fewer reviews", "Reviews travel with the paper, desk rejection"):
            (("reviews_per_paper", base.reviews_per_paper * 0.75),),
        ("gates submissions", "Submission fee"): (("overhead", base.overhead + 0.02),),
        ("gates submissions", "Review for your own papers"): (("reciprocity", True),),
        ("gates submissions", "Cap of 3 submissions a year"): (("max_papers", 3),),
        ("gates submissions", "Cap of 5 submissions a year"): (("max_papers", 5),),
        ("gates submissions", "Cap of 10 submissions a year"): (("max_papers", 10),),
        ("changes what counts", "Top-X"): (("rule", topx),),
        ("stress test", "AI writing (half the overhead)"): (("overhead", base.overhead * 0.5),),
    }


def run_proposals(base, seeds=range(5), year=50):
    """Review load before, right after and long after each proposal, and its later slope."""
    rows = []
    for (group, name), change in proposals(base).items():
        for s in seeds:
            h = simulate(replace(base, change_year=year, change=change), s)
            load = h.review_load.values
            over = np.flatnonzero(load[year:] > 1)
            rows.append({"group": group, "proposal": name, "seed": s,
                         "before": load[year - 1], "after": load[year + 1:year + 6].mean(),
                         "end": load[-1],
                         "years_to_overload": over[0] if over.size else np.nan,
                         "slope_per_century": 100 * np.polyfit(np.arange(100), load[-100:], 1)[0],
                         "papers_end": h.papers.values[-1], "knowledge_end": h.knowledge.values[-20:].mean()})
    return pd.DataFrame(rows).groupby(["group", "proposal"], sort=False).mean().drop(columns="seed")


def regimes(seeds=range(3), years=300):
    """From time-limited to idea-limited research: returns to time (alpha), luck, spread
    of ideas and value of time, for counting and top-X. Papers a year and free time."""
    rows = []
    for alpha in (0.5, 0.2, 0.0):
        for luck in (0.5, 1.0):
            for value in (0.0, 1.0, 2.0):
                for idea_sd in (0.0, 0.5, 1.0):
                    for name in ("Pure count", "Top-X (best X by quality)"):
                        p = Core(years=years, alpha=alpha, luck_sd=luck, value_of_time=value,
                                 idea_sd=idea_sd, rule=FRAMEWORKS[name])
                        h = pd.concat(simulate(p, s) for s in seeds).groupby("year").mean()
                        rows.append({"alpha": alpha, "luck": luck, "value_of_time": value,
                                     "idea_sd": idea_sd, "rule": name,
                                     "papers_y150": h.papers.iloc[150], "papers_end": h.papers.iloc[-1],
                                     "load_end": h.review_load.iloc[-1], "free_end": h.free_time.iloc[-1]})
    return pd.DataFrame(rows)


def settling(seeds=range(3), years=300):
    """Where counting settles, if anywhere: value of time against the fixed cost of a paper
    (halving that cost is what AI writing help would do)."""
    rows = []
    for value in (1, 2, 5, 10, 20):
        for overhead in (0.1, 0.05, 0.025):
            p = Core(years=years, value_of_time=value, overhead=overhead)
            h = pd.concat(simulate(p, s) for s in seeds).groupby("year").mean()
            rows.append({"value_of_time": value, "overhead": overhead, "papers_end": h.papers.iloc[-1],
                         "load_end": h.review_load.iloc[-1], "free_end": h.free_time.iloc[-1]})
    return pd.DataFrame(rows)


def scenarios(seeds=range(5)):
    base = Core(years=150)
    cases = {
        "count": base,
        "top-X": replace(base, rule=FRAMEWORKS["Top-X (best X by quality)"]),
        "count, reviewers paid from year 50": replace(base, change_year=50,
                                                      change=(("willing", base.willing * 1.5),)),
        "count, then top-X from year 50": replace(base, change_year=50, change=(
            ("rule", FRAMEWORKS["Top-X (best X by quality)"]),)),
    }
    rows = [df.assign(scenario=name, seed=s)
            for name, p in cases.items() for s in seeds for df in [simulate(p, s)]]
    return pd.concat(rows)


def knowledge_condition(seeds=range(3)):
    """Count vs top-X knowledge across alpha and the knowledge exponent."""
    rows = []
    for a in (0.2, 0.35, 0.5, 0.65, 0.8):
        for b in (1.0, 1.5, 2.0):
            for rule in ("Pure count", "Top-X (best X by quality)"):
                for s in seeds:
                    h = simulate(Core(alpha=a, knowledge_exponent=b, rule=FRAMEWORKS[rule], years=120), s)
                    rows.append({"alpha": a, "beta": b, "rule": rule, "seed": s,
                                 "knowledge": h.knowledge.iloc[-20:].mean(),
                                 "papers": h.papers.iloc[-20:].mean()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = Path("results")
    out.mkdir(exist_ok=True)
    payoff_curves().to_csv(out / "core_payoffs.csv", index=False)
    s = scenarios()
    s.to_csv(out / "core_scenarios.csv", index=False)
    print(s.groupby(["scenario", "year"])[["papers", "review_load"]].mean()
          .unstack(0).iloc[[0, 25, 49, 60, 80, 100, 149]].round(2).to_string())
    f = frameworks()
    f.to_csv(out / "core_frameworks.csv")
    print(f.round(2).to_string())
    frameworks(Core(years=300, standards="relative")).to_csv(out / "core_frameworks_relative.csv")
    for standards in ("fixed", "relative"):
        m = frameworks_map(Core(years=300, standards=standards)).assign(standards=standards)
        m.to_csv(out / f"core_map_{standards}.csv", index=False)
        print(m.pivot(index="weak_paper_worth", columns="papers_that_count", values="review_load")
              .round(2).to_string())
    worlds = ["Pure count", "ERA tiers (A* 4, A 3, B 2, C 1)", "Top-X (best X by quality)"]
    pr = pd.concat(run_proposals(Core(years=200, overload_noise=1.0, rule=FRAMEWORKS[w])).assign(world=w)
                   for w in worlds)
    pr.to_csv(out / "core_proposals.csv")
    print(pr.round(2).to_string())
    regimes().to_csv(out / "core_regimes.csv", index=False)
    st = settling()
    st.to_csv(out / "core_settling.csv", index=False)
    print(st.pivot(index="value_of_time", columns="overhead", values="papers_end").round(2).to_string())
    kc = knowledge_condition()
    kc.to_csv(out / "core_knowledge.csv", index=False)
    print(kc.groupby(["alpha", "beta", "rule"]).knowledge.mean().unstack().round(2).to_string())
