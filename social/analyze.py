"""
Step 4: trends, topics and proposed interventions, from the coded posts.

    python analyze.py

Outputs (data/results/), all aggregates and safe to share:
  trend_search.csv          review posts per month, per 1,000 baseline academic posts
  trend_panel.csv           share of the panel's own posts that are about review, per month
  topics_by_quarter.csv     share of review posts touching each topic
  interventions.csv         how often each intervention is raised, by how many authors,
                            and which model lever represents it
  precision.csv             rule precision against hand-coding (once validation_sample.csv is filled in)
  fig_trends.png, fig_interventions.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from codebook import INTERVENTIONS, TOPICS

RAW, CODED, OUT = Path("data/raw"), Path("data/coded"), Path("data/results")
MIN_AUTHORS = 5            # suppress counts from fewer distinct authors than this


def trend_search(df):
    """Review posts found by search, scaled by the volume of general academic posting."""
    windows = pd.read_csv(RAW / "windows.csv")
    windows["month"] = windows["since"].str[:7]
    base = windows[windows.kind == "baseline"].copy()
    base["count"] = base["hits_total"].fillna(base["retrieved"])
    baseline = base.groupby("month").agg(baseline_posts=("count", "sum"),
                                         baseline_lower_bound=("truncated", "any"))
    truncated_review = windows[windows.kind == "review"].groupby("month")["truncated"].any()
    review = df[df.from_review_search & df.relevant].groupby("month").agg(
        review_posts=("post_id", "size"), review_authors=("author_id", "nunique"))
    out = baseline.join(review, how="left").fillna({"review_posts": 0, "review_authors": 0})
    out["review_search_truncated"] = truncated_review.reindex(out.index).fillna(False)
    out["review_per_1000_baseline"] = 1000 * out.review_posts / out.baseline_posts
    return out


def trend_panel(df):
    """Share of panel members' own posts that are about review, all members and a fixed cohort."""
    panel = df[df.from_panel]
    months = sorted(panel.month.unique())
    first, last = set(months[:6]), set(months[-6:])
    active = panel.groupby("author_id")["month"].agg(set)
    cohort = active[active.map(lambda m: bool(m & first) and bool(m & last))].index
    rows = []
    for label, sub in (("all", panel), ("cohort", panel[panel.author_id.isin(cohort)])):
        g = sub.groupby("month").agg(posts=("post_id", "size"), review_posts=("relevant", "sum"),
                                     authors=("author_id", "nunique"))
        g["share_review"] = g.review_posts / g.posts
        g["group"] = label
        rows.append(g)
    out = pd.concat(rows).reset_index()
    out.attrs["cohort_size"] = len(cohort)
    return out


def topics_by_quarter(df):
    rel = df[df.relevant].copy()
    rel["quarter"] = rel["created_at"].dt.to_period("Q").astype(str)
    cols = [f"topic_{t}" for t in TOPICS]
    out = rel.groupby("quarter")[cols].mean()
    out["review_posts"] = rel.groupby("quarter").size()
    return out


def interventions(df):
    rows = []
    for name, spec in INTERVENTIONS.items():
        hits = df[df[f"iv_{name}"]]
        authors = hits.author_id.nunique()
        rows.append({"intervention": name, "lever": spec["lever"], "model_status": spec["status"],
                     "posts": len(hits) if authors >= MIN_AUTHORS else None,
                     "authors": authors if authors >= MIN_AUTHORS else f"<{MIN_AUTHORS}",
                     "first_month": hits.month.min() if len(hits) else None})
    out = pd.DataFrame(rows)
    out["_sort"] = pd.to_numeric(out.authors, errors="coerce").fillna(0)
    return out.sort_values("_sort", ascending=False).drop(columns="_sort")


def precision():
    """Of the posts a rule flags, the share a person confirms."""
    path = CODED / "validation_sample.csv"
    if not path.exists():
        return None
    v = pd.read_csv(path, dtype=str).fillna("")
    # Excel saves True/False as TRUE/FALSE and may add spaces; normalise before comparing.
    v = v.apply(lambda c: c.str.strip())
    for c in v:
        if c == "relevant" or c.startswith(("topic_", "iv_")):
            v[c] = v[c].str.lower().map({"true": "True", "false": "False", "1": "True", "0": "False"}).fillna("")
    if not (v.relevant_human != "").any():
        return None
    v = v[v.relevant_human != ""]
    rows = [{"rule": "relevant", "flagged": (v.relevant == "True").sum(),
             "confirmed": ((v.relevant == "True") & (v.relevant_human == "1")).sum(),
             "missed": ((v.relevant != "True") & (v.relevant_human == "1")).sum()}]
    for col, human in [(c, "topics_human") for c in v if c.startswith("topic_")] + \
                      [(c, "interventions_human") for c in v if c.startswith("iv_")]:
        name = col.split("_", 1)[1]
        flagged = v[col] == "True"
        said = v[human].str.split(";").map(lambda xs: name in [x.strip() for x in xs])
        rows.append({"rule": col, "flagged": flagged.sum(), "confirmed": (flagged & said).sum(),
                     "missed": (~flagged & said).sum()})
    out = pd.DataFrame(rows)
    out["precision"] = out.confirmed / out.flagged.where(out.flagged > 0)
    return out


def figures(search, panel, iv):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    ax.plot(pd.to_datetime(search.index), search.review_per_1000_baseline, color="#2a6fdb", lw=2)
    ax.set_title("Review posts found by search,\nper 1,000 general academic posts", loc="left", fontsize=10)
    ax = axes[1]
    for group, style in (("all", ":"), ("cohort", "-")):
        g = panel[panel.group == group]
        ax.plot(pd.to_datetime(g.month), 100 * g.share_review, "#2a6fdb", ls=style, lw=2,
                label=f"{group} ({panel.attrs.get('cohort_size', '?')} accounts)" if group == "cohort" else group)
    ax.set_title("Share of panel academics' posts about review (%)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(OUT / "fig_trends.png", dpi=160)

    shown = iv[pd.to_numeric(iv.authors, errors="coerce").notna()].iloc[::-1]
    colour = {"built": "#2a6fdb", "easy": "#8fb3ee", "new": "#bdbdbd"}
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(shown) + 1))
    ax.barh(shown.intervention, shown.authors.astype(int), color=[colour[s] for s in shown.model_status])
    ax.set_xlabel("distinct authors raising it")
    ax.set_title("Interventions raised on Bluesky, by whether the model has them\n"
                 "(dark: built; light: easy to add; grey: needs new structure)", loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_interventions.png", dpi=160)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CODED / "posts_coded.csv", parse_dates=["created_at"])
    search, panel, iv = trend_search(df), trend_panel(df), interventions(df)
    search.to_csv(OUT / "trend_search.csv")
    panel.to_csv(OUT / "trend_panel.csv", index=False)
    topics_by_quarter(df).to_csv(OUT / "topics_by_quarter.csv")
    iv.to_csv(OUT / "interventions.csv", index=False)
    prec = precision()
    if prec is not None:
        prec.to_csv(OUT / "precision.csv", index=False)
        print(prec.round(2).to_string(index=False))
    figures(search, panel, iv)
    print(iv.to_string(index=False))


if __name__ == "__main__":
    main()
