"""
Offline test of the pipeline on synthetic posts: no network, no account.

    python test_offline.py

Runs collect.py's window splitting against a fake search client, then
code_posts.py and analyze.py on synthetic data in a temporary folder.
"""

import json
import os
import random
import shutil
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent

REVIEW_TEXTS = [
    "Third review request this week. Reviewer fatigue is real, I have to decline to review again",
    "Reviewer 2 clearly didn't read the paper. Peer review is broken",
    "We should pay reviewers. Unpaid review props up publisher profit.",
    "Judge researchers on their best 3 papers, narrative CV, DORA. Peer review would recover.",
    "Another paper mill special issue in an MDPI journal. Peer review failed here",
    "Still under review after 9 months. Peer review delays are killing my PhD",
    "Publish, review, curate: the eLife model of peer review makes more sense than accept/reject",
    "As handling editor I can't find reviewers for this manuscript",
    "Peer review of the new restaurant: great pasta",          # not academic: should be rejected
]
OTHER_TEXTS = ["New paper out today on soil carbon!", "Our preprint is up", "Coffee first", "Teaching day"]


class FakeClient:
    """Returns 250 posts per day, so a month needs splitting at MAX_PAGES = 10."""

    def search_posts(self, q, since, until, cursor=None, lang="en"):
        s = datetime.strptime(since, "%Y-%m-%dT%H:%M:%SZ")
        u = datetime.strptime(until, "%Y-%m-%dT%H:%M:%SZ")
        total = int((u - s).total_seconds() / 86400 * 250)
        offset = int(cursor or 0)
        n = min(100, total - offset)
        posts = [{"uri": f"at://did:fake/{q}/{since}/{offset + i}", "author": {"did": f"did:fake:{i % 40}"},
                  "record": {"text": random.choice(REVIEW_TEXTS), "createdAt": since}} for i in range(max(n, 0))]
        return {"posts": posts, "cursor": str(offset + n) if offset + n < total else None, "hitsTotal": total}


def test_splitting():
    import collect
    out = open(os.devnull, "w")
    since = datetime(2024, 3, 1, tzinfo=timezone.utc)
    n, hits, cut = collect.search_window(FakeClient(), '"peer review"', since, since + timedelta(days=8), out)
    assert n == 8 * 250 and not cut, (n, cut)
    print(f"window splitting: retrieved {n} of {8 * 250}, truncated={cut}  OK")


class FlakyClient(FakeClient):
    """Like FakeClient, but fails whenever a search pages deeper than 4 pages."""

    def search_posts(self, q, since, until, cursor=None, lang="en"):
        from bsky import ApiError
        if cursor and int(cursor) >= 400:
            raise ApiError("HTTP 502: simulated failure deep in a busy window")
        return super().search_posts(q, since, until, cursor, lang)


def test_flaky_search():
    import collect
    out = open(os.devnull, "w")
    since = datetime(2024, 3, 1, tzinfo=timezone.utc)
    n, hits, cut = collect.search_window(FlakyClient(), '"peer review"', since, since + timedelta(days=8), out)
    # Each day has 250 posts, under the 400-post failure depth, so splitting recovers everything.
    assert n >= 8 * 250 and not cut, (n, cut)
    print(f"failures deep in a window: split and recovered {n} posts, truncated={cut}  OK")


def test_retry():
    """A server error is retried; a refused request raises ApiError instead of looping."""
    import bsky

    class Response:
        def __init__(self, code):
            self.status_code, self.text, self.headers = code, "{}", {}
            self.ok = code < 400

        def json(self):
            return {"posts": []}

    codes = iter([502, 200])
    client = bsky.Bluesky(login=False)
    client.http.get = lambda *a, **k: Response(next(codes))
    bsky.time.sleep = lambda s: None
    assert client.get("x", {}) == {"posts": []}
    client.http.get = lambda *a, **k: Response(400)
    try:
        client.get("x", {})
        raise AssertionError("a 400 should raise ApiError")
    except bsky.ApiError:
        pass
    print("retry after a server error, no retry loop on a refused request  OK")


def synthetic_data(root):
    raw = root / "data/raw"
    raw.mkdir(parents=True)
    rng = random.Random(3)
    months = [f"{y}-{m:02d}" for y in (2024, 2025) for m in range(1, 13)]
    with (raw / "posts.jsonl").open("w") as f:
        for k, month in enumerate(months):
            for i in range(30 + 3 * k):                # review talk grows over time
                f.write(json.dumps({"uri": f"at://r/{month}/{i}", "author_did": f"did:a{rng.randint(0, 120)}",
                                    "created_at": f"{month}-15T12:00:00Z", "text": rng.choice(REVIEW_TEXTS),
                                    "langs": "en", "is_reply": False, "likes": 1, "reposts": 0,
                                    "source": "review_search", "query": '"peer review"'}) + "\n")
    with (raw / "windows.csv").open("w") as f:
        f.write("query,kind,since,until,retrieved,hits_total,truncated\n")
        for k, month in enumerate(months):
            f.write(f'"""peer review""",review,{month}-01T00:00:00Z,x,{30 + 3 * k},,False\n')
            f.write(f'"""preprint""",baseline,{month}-01T00:00:00Z,x,100,{5000 + 400 * k},False\n')
    with (raw / "panel_posts.jsonl").open("w") as f:
        for author in range(60):
            for k, month in enumerate(months):
                for i in range(20):
                    text = rng.choice(REVIEW_TEXTS) if rng.random() < 0.03 + 0.002 * k else rng.choice(OTHER_TEXTS)
                    f.write(json.dumps({"uri": f"at://p/{author}/{month}/{i}", "author_did": f"did:p{author}",
                                        "created_at": f"{month}-10T09:00:00Z", "text": text, "langs": "en",
                                        "is_reply": False, "likes": 0, "reposts": 0, "source": "panel",
                                        "query": None}) + "\n")


def main():
    os.chdir(HERE)
    test_splitting()
    test_flaky_search()
    test_retry()
    root = Path(tempfile.mkdtemp())
    try:
        synthetic_data(root)
        os.chdir(root)
        import code_posts
        import analyze
        code_posts.main()
        analyze.main()
        coded = __import__("pandas").read_csv("data/coded/posts_coded.csv")
        restaurant = coded[coded.text.str.contains("restaurant")]
        assert not restaurant.relevant.any(), "non-academic 'peer review' post was kept"
        assert "did:" not in open("data/coded/posts_coded.csv").read(), "raw account ids leaked"
        assert (root / "data/results/fig_trends.png").exists()
        print("coding, pseudonymisation and analysis on synthetic data  OK")
    finally:
        os.chdir(HERE)
        shutil.rmtree(root)


if __name__ == "__main__":
    main()
