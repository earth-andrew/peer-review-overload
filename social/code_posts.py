"""
Step 3: code every collected post with the codebook, and draw a validation
sample for hand-coding.

    python code_posts.py

Outputs (data/coded/):
  posts_coded.csv        one row per post: relevance, topic and intervention flags.
                         Holds post text and pseudonymous ids: keep it private.
  validation_sample.csv  posts to hand-code; fill the *_human columns, then run
                         analyze.py, which reports the precision of each rule.

Authors and posts are replaced by salted hashes. The salt (data/salt.txt) never
leaves your machine, so the ids cannot be traced back to accounts from the
outputs alone.
"""

import hashlib
import json
import re
import secrets
from pathlib import Path

import pandas as pd

from codebook import ACADEMIC_CONTEXT, INTERVENTIONS, REVIEW_QUERIES, TOPICS

RAW, CODED = Path("data/raw"), Path("data/coded")


def salt():
    path = Path("data/salt.txt")
    if not path.exists():
        path.write_text(secrets.token_hex(16))
    return path.read_text().strip()


def pseudonym(value, s):
    return hashlib.sha256((s + value).encode()).hexdigest()[:16]


def load_posts():
    rows = []
    for name in ("posts.jsonl", "panel_posts.jsonl"):
        path = RAW / name
        if path.exists():
            with path.open() as f:
                rows += [json.loads(line) for line in f]
    df = pd.DataFrame(rows)
    # A post found by several searches, or by search and the panel, is kept once
    # with a flag for each way it was found.
    sources = df.groupby("uri")["source"].agg(lambda s: set(s))
    df = df.drop_duplicates("uri").set_index("uri")
    for src in ("review_search", "reform_search", "baseline_search", "panel"):
        df[f"from_{src}"] = sources.map(lambda s, src=src: src in s)
    return df.reset_index()


def code(df):
    review_phrase = "|".join(re.escape(q.strip('"')) for q in REVIEW_QUERIES)
    text = df["text"].fillna("")
    about_review = text.str.contains(review_phrase, case=False, regex=True)
    academic = text.str.contains(ACADEMIC_CONTEXT, case=False, regex=True)
    df["relevant"] = about_review & academic          # posts about review or editing (trends, topics)
    for name, pattern in TOPICS.items():
        df[f"topic_{name}"] = df["relevant"] & text.str.contains(pattern, case=False, regex=True)
    # A reform counts if the post proposes it in an academic context, whether or not it
    # also uses one of the review phrases: the same test for every reform.
    for name, spec in INTERVENTIONS.items():
        df[f"iv_{name}"] = academic & text.str.contains(spec["pattern"], case=False, regex=True)
    return df


def validation_sample(df, seed=7):
    """Relevant posts at random, rule-rejected search hits (to find misses), and every intervention type."""
    parts = [df[df.relevant].sample(min(150, df.relevant.sum()), random_state=seed),
             df[df.from_review_search & ~df.relevant].sample(
                 min(75, (df.from_review_search & ~df.relevant).sum()), random_state=seed)]
    for name in INTERVENTIONS:
        hits = df[df[f"iv_{name}"]]
        parts.append(hits.sample(min(10, len(hits)), random_state=seed))
    sample = pd.concat(parts).drop_duplicates("post_id").sample(frac=1, random_state=seed)
    keep = ["post_id", "created_at", "text", "relevant"] + \
           [c for c in df if c.startswith(("topic_", "iv_")) and sample[c].any()]
    sample = sample[keep].copy()
    sample["relevant_human"] = ""          # 1 = about scholarly review or editing, 0 = not
    sample["topics_human"] = ""            # topic names from the codebook, separated by ;
    sample["interventions_human"] = ""     # intervention names, separated by ;
    sample["stance_human"] = ""            # proposes / supports / opposes / reports / jokes
    sample["new_intervention_human"] = ""  # anything proposed that the codebook lacks
    return sample


def main():
    CODED.mkdir(parents=True, exist_ok=True)
    s = salt()
    df = load_posts()
    df["post_id"] = df["uri"].map(lambda u: pseudonym(u, s))
    df["author_id"] = df["author_did"].map(lambda d: pseudonym(d, s))
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce", format="mixed")
    df = df.dropna(subset=["created_at"])
    df["month"] = df["created_at"].dt.strftime("%Y-%m")
    df = code(df).drop(columns=["uri", "author_did"])
    df.to_csv(CODED / "posts_coded.csv", index=False)
    validation_sample(df).to_csv(CODED / "validation_sample.csv", index=False)
    print(f"{len(df)} posts coded; {df.relevant.sum()} about review or editing")
    print(df[[c for c in df if c.startswith("iv_")]].sum().sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
