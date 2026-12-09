"""
Step 2: build a panel of academic accounts and collect everything they post.

The panel answers the question the search counts cannot: among the same
academics, has the share of posts about review and editing changed? Following
the same people separates a real change in what academics talk about from
academics arriving on Bluesky.

Panel members are sampled from the authors of the baseline posts (general
academic phrases), not from authors of review posts, so the panel is not
selected on the outcome. Profiles must look academic (codebook.ACADEMIC_PROFILE).

    python panel.py --size 600 --start 2023-07

Needs no login. Results go to data/raw/panel_authors.csv and panel_posts.jsonl;
the run can be stopped and restarted.
"""

import argparse
import csv
import json
import random
import re
from pathlib import Path

from bsky import Bluesky, flatten
from codebook import ACADEMIC_PROFILE

RAW = Path("data/raw")
MAX_POSTS_PER_AUTHOR = 5000


def baseline_authors():
    dids = set()
    with (RAW / "posts.jsonl").open() as f:
        for line in f:
            post = json.loads(line)
            if post["source"] == "baseline_search":
                dids.add(post["author_did"])
    return sorted(dids)


def choose_panel(client, size, seed):
    path = RAW / "panel_authors.csv"
    if path.exists():
        with path.open() as f:
            return list(csv.DictReader(f))
    academic = re.compile(ACADEMIC_PROFILE, re.I)
    candidates = baseline_authors()
    random.Random(seed).shuffle(candidates)
    panel = []
    for i in range(0, len(candidates), 100):
        for prof in client.profiles(candidates[i:i + 100]):
            text = f"{prof.get('displayName', '')} {prof.get('description', '')}"
            if academic.search(text):
                panel.append({"did": prof["did"], "account_created": prof.get("createdAt", ""),
                              "followers": prof.get("followersCount", 0),
                              "posts_total": prof.get("postsCount", 0)})
        if len(panel) >= size:
            break
    panel = panel[:size]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(panel[0]))
        w.writeheader()
        w.writerows(panel)
    print(f"panel: {len(panel)} academic accounts from {len(candidates)} baseline authors")
    return panel


def collect_feed(client, did, start, out):
    cursor, n = None, 0
    while n < MAX_POSTS_PER_AUTHOR:
        page = client.author_feed(did, cursor)
        items = page.get("feed", [])
        for item in items:
            if "reason" in item:          # a repost by this author, not their own post
                continue
            post = flatten(item["post"], "panel")
            if post["author_did"] != did:
                continue
            if post["created_at"] and post["created_at"] < start:
                return n
            out.write(json.dumps(post) + "\n")
            n += 1
        cursor = page.get("cursor")
        if not cursor or not items:
            return n
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=600)
    ap.add_argument("--start", default="2023-07")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    client = Bluesky(login=False)
    panel = choose_panel(client, args.size, args.seed)
    done_path = RAW / "panel_done.txt"
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    with (RAW / "panel_posts.jsonl").open("a") as out, done_path.open("a") as log:
        for k, member in enumerate(panel):
            if member["did"] in done:
                continue
            try:
                n = collect_feed(client, member["did"], f"{args.start}-01", out)
            except Exception as e:                       # deleted or suspended accounts
                print(f"  skipped {member['did']}: {e}")
                n = 0
            out.flush()
            log.write(member["did"] + "\n")
            log.flush()
            print(f"{k + 1}/{len(panel)}  {n} posts")


if __name__ == "__main__":
    main()
