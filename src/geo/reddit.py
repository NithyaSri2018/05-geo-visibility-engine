"""Reddit ingestion through the official API (PRAW, read-only app credentials; no user login/scraping)."""
from __future__ import annotations

import logging
import os
import re


log = logging.getLogger("geo.reddit")

QUESTION_START = re.compile(
    r"^(how|what|which|why|when|where|does|do|did|is|are|can|could|should|will|would|any|anyone|"
    r"has|have|recommend|suggest|need|help|looking)\b",
    re.I,
)
PAIN = re.compile(r"hair ?fall|hair ?loss|shedding|thinning|receding|bald|dandruff|not working|no results|side effect", re.I)


def looks_like_question(text: str) -> bool:
    t = text.strip()
    return "?" in t or bool(QUESTION_START.match(t)) or bool(PAIN.search(t[:200]))


def _signal(rid, kind, sub, title, text, url, created_utc, score, num_comments) -> dict:
    return {
        "reddit_id": rid, "source": "reddit", "kind": kind, "subreddit": sub, "title": title, "text": text, "url": url,
        "created_utc": int(created_utc), "score": int(score or 0), "num_comments": int(num_comments or 0),
    }


def fetch_live(cfg: dict, subs_cfg: dict) -> list[dict]:
    import praw
    import prawcore

    cid, secret = os.environ.get("REDDIT_CLIENT_ID"), os.environ.get("REDDIT_CLIENT_SECRET")
    if not cid or not secret:
        raise RuntimeError("REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET are not set")
    reddit = praw.Reddit(
        client_id=cid,
        client_secret=secret,
        user_agent=os.environ.get("REDDIT_USER_AGENT", "geo-visibility-engine/0.1 (read-only research)"),
        check_for_async=False,
    )
    reddit.read_only = True
    relevant = re.compile(subs_cfg["relevance_regex"], re.I)
    out: dict[str, dict] = {}
    posts_for_comments = []

    for sub in subs_cfg["subreddits"]:
        try:
            sr = reddit.subreddit(sub)
            for q in subs_cfg["search_queries"]:
                for p in sr.search(q, sort="new", time_filter=cfg["reddit_time_filter"], limit=cfg["reddit_search_limit"]):
                    body = (p.selftext or "")[: cfg["reddit_max_chars"]]
                    full = f"{p.title}\n{body}".strip()
                    if not relevant.search(full) or p.removed_by_category:
                        continue
                    out[f"t3_{p.id}"] = _signal(
                        f"t3_{p.id}", "post", sub, p.title, full, f"https://www.reddit.com{p.permalink}",
                        p.created_utc, p.score, p.num_comments,
                    )
                    posts_for_comments.append(p)
            log.info("r/%s: %d relevant posts so far", sub, len(out))
        except (prawcore.exceptions.NotFound, prawcore.exceptions.Forbidden, prawcore.exceptions.Redirect) as exc:
            log.warning("Skipping r/%s (%s)", sub, type(exc).__name__)

    # Mine top-level comments of the busiest threads: replies are where follow-up questions live.
    posts_for_comments = sorted({p.id: p for p in posts_for_comments}.values(), key=lambda p: p.num_comments, reverse=True)
    for p in posts_for_comments[: cfg["reddit_comment_posts"]]:
        try:
            p.comments.replace_more(limit=0)
            for c in p.comments:
                body = (c.body or "").strip()
                if cfg["reddit_min_chars"] <= len(body) <= 600 and "?" in body and relevant.search(p.title + body):
                    out[f"t1_{c.id}"] = _signal(
                        f"t1_{c.id}", "comment", p.subreddit.display_name, p.title, body,
                        f"https://www.reddit.com{c.permalink}", c.created_utc, c.score, 0,
                    )
        except Exception as exc:  # one bad thread must not kill the run
            log.warning("comments of %s failed: %s", p.id, exc)
    return list(out.values())
