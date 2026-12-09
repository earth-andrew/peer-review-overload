"""
A quick check of the keyword rules behind the proposals figure: of the posts a rule
flags, what share actually propose that reform?

    python precision_check.py     # first run: writes data/coded/precision_sample_v2.csv
                                  # after you fill in its `proposes` column: prints precision

In the sample, mark each post in the `proposes` column:
    y  the post proposes or endorses this reform (even if briefly or as a question)
    n  it doesn't: it mentions the words for another reason
Leave `note` for anything worth remembering. Save as CSV (UTF-8).
"""

from pathlib import Path

import pandas as pd

CODED = Path("data/coded")
SAMPLE = CODED / "precision_sample_v2.csv"   # after the matched reform searches (v1: precision_sample.csv)
PREVIOUS = CODED / "precision_sample.csv"     # posts already coded there keep their codes
CATEGORIES = {k: 25 for k in ["submission_fees", "publisher_reform", "open_review", "pay_reviewers",
                              "submission_caps", "publish_review_curate", "evaluate_best_work",
                              "ai_review_assist", "faster_deadlines"]}  # at most this many each


def make_sample(seed=1):
    df = pd.read_csv(CODED / "posts_coded.csv", low_memory=False).drop_duplicates("post_id")
    parts = []
    for name, n in CATEGORIES.items():
        hits = df[df[f"iv_{name}"].astype(str).str.lower() == "true"]
        parts.append(hits.sample(min(n, len(hits)), random_state=seed)
                     .assign(category=name)[["category", "post_id", "created_at", "text"]])
    sample = pd.concat(parts).assign(proposes="", note="")
    if PREVIOUS.exists():  # carry over codes for posts already judged against the same reform
        old = pd.read_csv(PREVIOUS, dtype=str).fillna("").set_index(["category", "post_id"])
        key = list(zip(sample.category, sample.post_id))
        for col in ("proposes", "note"):
            sample[col] = [old[col].get(k, "") for k in key]
    sample.to_csv(SAMPLE, index=False, encoding="utf-8-sig")
    print(f"Wrote {SAMPLE}: " + ", ".join(f"{c} {len(p)}" for c, p in zip(CATEGORIES, parts)))


def report():
    s = pd.read_csv(SAMPLE, dtype=str).fillna("")
    s["proposes"] = s.proposes.str.strip().str.lower().str[:1]
    done = s[s.proposes.isin(["y", "n"])]
    out = done.groupby("category").agg(coded=("proposes", "size"),
                                       confirmed=("proposes", lambda x: (x == "y").sum()))
    out["precision"] = (out.confirmed / out.coded).round(2)
    out["still_to_code"] = s.groupby("category").size() - out.coded
    print(out.to_string())
    out.to_csv("data/results/precision_proposals_v2.csv")


if __name__ == "__main__":
    if SAMPLE.exists() and (pd.read_csv(SAMPLE, dtype=str).fillna("").proposes.str.strip() != "").any():
        report()
    elif SAMPLE.exists():
        print(f"{SAMPLE} exists but nothing is coded yet. Fill in the `proposes` column, then run again.")
    else:
        make_sample()
