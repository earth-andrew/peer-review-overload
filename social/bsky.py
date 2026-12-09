"""
A small Bluesky (AT Protocol) client for research collection.

Post search needs a logged-in session: set BSKY_HANDLE and BSKY_APP_PASSWORD in
your environment, using an app password (Settings > Privacy and security > App
passwords), never your main password. Profile and author-feed reads use the
public AppView and need no login.
"""

import os
import time

import requests

AUTH_HOST = "https://bsky.social"            # login, and authenticated reads
PUBLIC_HOST = "https://public.api.bsky.app"  # unauthenticated reads (profiles, feeds)
PAUSE = 0.4                                  # seconds between calls; be a polite client


class ApiError(RuntimeError):
    """A call that still failed after retrying; carries the last status for diagnosis."""


class Bluesky:
    def __init__(self, login=True):
        self.http = requests.Session()
        self.http.headers["User-Agent"] = "peer-review-abm-research (contact: set BSKY_CONTACT)"
        if os.environ.get("BSKY_CONTACT"):
            self.http.headers["User-Agent"] = f"peer-review-abm-research ({os.environ['BSKY_CONTACT']})"
        self.access = self.refresh = None
        if login:
            self.login()

    def login(self):
        handle, password = os.environ.get("BSKY_HANDLE"), os.environ.get("BSKY_APP_PASSWORD")
        if not handle or not password:
            raise SystemExit("Set BSKY_HANDLE and BSKY_APP_PASSWORD (an app password) to search posts.")
        r = self.http.post(f"{AUTH_HOST}/xrpc/com.atproto.server.createSession",
                           json={"identifier": handle, "password": password}, timeout=30)
        r.raise_for_status()
        self.access, self.refresh = r.json()["accessJwt"], r.json()["refreshJwt"]

    def _refresh(self):
        r = self.http.post(f"{AUTH_HOST}/xrpc/com.atproto.server.refreshSession",
                           headers={"Authorization": f"Bearer {self.refresh}"}, timeout=30)
        if r.ok:
            self.access, self.refresh = r.json()["accessJwt"], r.json()["refreshJwt"]
        else:
            self.login()

    def get(self, method, params, auth=False, tries=8):
        """GET an XRPC method, waiting out rate limits, server errors and dropped connections."""
        host = AUTH_HOST if auth else PUBLIC_HOST
        last = "no response"
        for attempt in range(tries):
            headers = {"Authorization": f"Bearer {self.access}"} if auth else {}
            try:
                r = self.http.get(f"{host}/xrpc/{method}", params=params, headers=headers, timeout=60)
            except requests.RequestException as e:          # dropped connection, timeout
                last = type(e).__name__
                time.sleep(min(300, 15 * 2 ** attempt))
                continue
            time.sleep(PAUSE)
            last = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code == 429:
                reset = r.headers.get("ratelimit-reset")
                wait = max(5, int(reset) - int(time.time())) if reset else 60
                print(f"  rate limited; waiting {wait}s")
                time.sleep(min(wait, 900))
                continue
            if r.status_code in (400, 401) and auth and "xpired" in r.text:
                self._refresh()
                continue
            if r.status_code >= 500:
                wait = min(300, 15 * 2 ** attempt)                 # 15 s, 30 s, 1 min ... 5 min
                print(f"  server error {r.status_code}; retrying in {wait}s")
                time.sleep(wait)
                continue
            if not r.ok:                                           # a request the server refuses
                raise ApiError(f"{method}: {last}")
            return r.json()
        raise ApiError(f"{method} failed after {tries} tries ({last})")

    # --- the three calls the study uses ------------------------------------------

    def search_posts(self, q, since, until, cursor=None, lang="en"):
        params = {"q": q, "since": since, "until": until, "sort": "latest", "limit": 100}
        if lang:
            params["lang"] = lang
        if cursor:
            params["cursor"] = cursor
        return self.get("app.bsky.feed.searchPosts", params, auth=True)

    def profiles(self, dids):
        out = []
        for i in range(0, len(dids), 25):
            out += self.get("app.bsky.actor.getProfiles", {"actors": dids[i:i + 25]})["profiles"]
        return out

    def author_feed(self, did, cursor=None):
        params = {"actor": did, "limit": 100, "filter": "posts_with_replies"}
        if cursor:
            params["cursor"] = cursor
        return self.get("app.bsky.feed.getAuthorFeed", params)


def flatten(post_view, source, query=None):
    """Keep only what the study needs from a post."""
    rec = post_view.get("record", {})
    return {
        "uri": post_view["uri"],
        "author_did": post_view["author"]["did"],
        "created_at": rec.get("createdAt"),
        "text": rec.get("text", ""),
        "langs": ",".join(rec.get("langs", []) or []),
        "is_reply": "reply" in rec,
        "likes": post_view.get("likeCount", 0),
        "reposts": post_view.get("repostCount", 0),
        "source": source,
        "query": query,
    }
