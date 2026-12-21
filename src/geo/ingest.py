"""Collect signals from every configured source and upsert them (dedupe by signal id).

Sources switch on by credentials: Reddit (REDDIT_CLIENT_ID/SECRET) and YouTube (YOUTUBE_API_KEY).
A source that fails does not stop the others; the stage still reports failure at the end so the job is red.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone

from . import config, db, reddit, youtube

log = logging.getLogger("geo.ingest")


def collect() -> tuple[list[dict], dict, list[str]]:
    """Returns (items, per-source counts, errors)."""
    cfg = config.settings()
    if config.MOCK:
        from . import mock

        items = mock.mock_signals()
        return items, {"mock": len(items)}, []

    items, counts, errors, configured = [], {}, [], 0
    if os.environ.get("REDDIT_CLIENT_ID") and os.environ.get("REDDIT_CLIENT_SECRET"):
        configured += 1
        try:
            got = reddit.fetch_live(cfg, config.subreddits())
            items += got
            counts["reddit"] = len(got)
        except Exception as exc:
            errors.append(f"reddit: {type(exc).__name__}: {str(exc)[:160]}")
    else:
        log.warning("Reddit credentials not set: skipping Reddit")
    if os.environ.get("YOUTUBE_API_KEY"):
        configured += 1
        try:
            got = youtube.fetch_live(cfg, config.subreddits()["relevance_regex"])
            items += got
            counts["youtube"] = len(got)
        except Exception as exc:
            errors.append(f"youtube: {type(exc).__name__}: {str(exc)[:160]}")
    else:
        log.warning("YOUTUBE_API_KEY not set: skipping YouTube")
    if not configured:
        errors.append("no data source configured: set REDDIT_CLIENT_ID/REDDIT_CLIENT_SECRET and/or YOUTUBE_API_KEY")
    return items, counts, errors


def store(conn, items: list[dict]) -> dict:
    cfg = config.settings()
    new = refreshed = skipped = 0
    now = db.now_iso()
    for s in items:
        text = s["text"].strip()
        if len(text) < cfg["reddit_min_chars"] or not reddit.looks_like_question(text):
            skipped += 1
            continue
        exists = conn.execute("SELECT 1 FROM signals WHERE reddit_id=?", (s["reddit_id"],)).fetchone()
        conn.execute(
            """INSERT INTO signals(reddit_id,source,kind,subreddit,title,text,url,created_utc,created_date,score,num_comments,first_seen,last_seen)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(reddit_id) DO UPDATE SET score=excluded.score, num_comments=excluded.num_comments, last_seen=excluded.last_seen""",
            (
                s["reddit_id"], s.get("source", "reddit"), s["kind"], s["subreddit"], s["title"], text, s["url"], s["created_utc"],
                datetime.fromtimestamp(s["created_utc"], timezone.utc).strftime("%Y-%m-%d"),
                s["score"], s["num_comments"], now, now,
            ),
        )
        if exists:
            refreshed += 1
        else:
            new += 1
    conn.commit()
    return {"new": new, "refreshed": refreshed, "skipped_not_question": skipped}


def run(conn, run_date: str) -> dict:
    items, counts, errors = collect()
    stats = {"fetched": counts, **store(conn, items)}  # store whatever we got, even if one source failed
    log.info("ingest: %s", stats)
    if errors:
        raise RuntimeError("; ".join(errors) + f" (stored {stats['new']} new signals from the sources that worked)")
    return stats
