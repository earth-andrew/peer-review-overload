"""
Step 1: search Bluesky for posts about peer review, and count a baseline of
general academic posts, month by month.

    export BSKY_HANDLE=you.bsky.social BSKY_APP_PASSWORD=xxxx-xxxx-xxxx-xxxx
    python collect.py --start 2023-07 --end 2026-11

Results go to data/raw/. The run can be stopped and restarted: finished
windows are logged in data/raw/windows.csv and skipped.

Review searches keep every post. Search returns newest posts first and may stop
paginating deep into a busy window, so a window that still has more results
after MAX_PAGES pages is split in half and searched again, down to single days.
Days still cut off are flagged as truncated in the log.

Reform searches (one matched set per proposed reform, in codebook.py) are
collected the same way as review searches and tagged reform_search.

Baseline searches only need a count per month (the denominator), plus one page
of posts per month from which the author panel is sampled (panel.py).
"""

import argparse
from functools import partial
import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from bsky import ApiError, Bluesky, flatten
from codebook import ACADEMIC_BASELINE_QUERIES, REFORM_QUERIES, REVIEW_QUERIES

RAW = Path("data/raw")
MAX_PAGES = 10             # 1,000 posts per window before splitting


def months(start, end):
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    while (y, m) <= (ey, em):
        first = datetime(y, m, 1, tzinfo=timezone.utc)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        yield first, datetime(y, m, 1, tzinfo=timezone.utc)


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def done_windows():
    log = RAW / "windows.csv"
    if not log.exists():
        return set()
    with log.open() as f:
        return {(r["query"], r["since"], r["until"]) for r in csv.DictReader(f)}


def log_window(row):
    log = RAW / "windows.csv"
    new = not log.exists()
    with log.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["query", "kind", "since", "until", "retrieved", "hits_total", "truncated"])
        if new:
            w.writeheader()
        w.writerow(row)


def search_window(client, q, since, until, out, source="review_search"):
    """Review posts: page through the window; split it if it is too busy to page through.

    Bluesky's search sometimes fails deep into a busy window. A failure is
    treated like running out of pages: the window is split in half and each
    half searched afresh, down to single days.
    """
    cursor, retrieved, hits_total = None, 0, None
    for _ in range(MAX_PAGES):
        try:
            page = client.search_posts(q, iso(since), iso(until), cursor)
        except ApiError as e:
            if until - since <= timedelta(days=1):
                if cursor is None:
                    raise                          # even one day fails from the start: give up for now
                print(f"  {since:%Y-%m-%d}: search stopped early ({e}); flagged as truncated")
                return retrieved, hits_total, True
            print(f"  {since:%Y-%m-%d} to {until:%Y-%m-%d}: search failed, splitting the window")
            break
        hits_total = page.get("hitsTotal", hits_total)
        posts = page.get("posts", [])
        retrieved += len(posts)
        for p in posts:
            out.write(json.dumps(flatten(p, source, q)) + "\n")
        cursor = page.get("cursor")
        if not cursor or not posts:
            return retrieved, hits_total, False
    if until - since > timedelta(days=1):
        mid = since + (until - since) / 2
        a = search_window(client, q, since, mid, out, source)
        b = search_window(client, q, mid, until, out, source)
        return a[0] + b[0], hits_total, a[2] or b[2]
    return retrieved, hits_total, True


def count_window(client, q, since, until, out):
    """Baseline posts: we need a count, plus one page of posts to sample academic authors from.

    The count is the API's hitsTotal when it gives one. Otherwise pages are counted
    up to MAX_PAGES and the result is flagged as a lower bound (truncated).
    """
    page = client.search_posts(q, iso(since), iso(until))
    posts = page.get("posts", [])
    for p in posts:
        out.write(json.dumps(flatten(p, "baseline_search", q)) + "\n")
    if page.get("hitsTotal") is not None:
        return len(posts), page["hitsTotal"], False
    retrieved, cursor = len(posts), page.get("cursor")
    for _ in range(MAX_PAGES - 1):
        if not cursor:
            return retrieved, None, False
        try:
            page = client.search_posts(q, iso(since), iso(until), cursor)
        except ApiError:
            return retrieved, None, True           # a lower bound, flagged
        retrieved += len(page.get("posts", []))
        cursor = page.get("cursor")
    return retrieved, None, bool(cursor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-07")
    ap.add_argument("--end", default=datetime.now(timezone.utc).strftime("%Y-%m"))
    ap.add_argument("--lang", default="en")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    client = Bluesky(login=True)
    finished = done_windows()
    jobs = [(q, "review", search_window) for q in REVIEW_QUERIES] + \
           [(q, "baseline", count_window) for q in ACADEMIC_BASELINE_QUERIES] + \
           [(q, "reform", partial(search_window, source="reform_search"))
            for qs in REFORM_QUERIES.values() for q in qs]
    with (RAW / "posts.jsonl").open("a") as out:
        for since, until in months(args.start, args.end):
            for q, kind, fetch in jobs:
                if (q, iso(since), iso(until)) in finished:
                    continue
                try:
                    n, hits, cut = fetch(client, q, since, until, out)
                except ApiError as e:
                    # Leave the window out of the log, so the next run tries it again.
                    out.flush()
                    print(f"{since:%Y-%m}  {kind:8s} {q:28s} FAILED, will retry on the next run ({e})")
                    continue
                out.flush()
                log_window({"query": q, "kind": kind, "since": iso(since), "until": iso(until),
                            "retrieved": n, "hits_total": hits, "truncated": cut})
                print(f"{since:%Y-%m}  {kind:8s} {q:28s} {n:6d}{'  (truncated)' if cut else ''}")


if __name__ == "__main__":
    main()
