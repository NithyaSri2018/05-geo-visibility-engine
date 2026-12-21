"""SQLite storage. Every table has a natural primary key, so reruns upsert instead of duplicating."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS signals(
  reddit_id TEXT PRIMARY KEY,          -- unique signal id: t3_/t1_ (Reddit post/comment) or yt_ (YouTube comment)
  source TEXT DEFAULT 'reddit',        -- 'reddit' | 'youtube'
  kind TEXT, subreddit TEXT,           -- subreddit = community label (subreddit name, or YouTube channel title)
  title TEXT, text TEXT, url TEXT,
  created_utc INTEGER, created_date TEXT, score INTEGER, num_comments INTEGER,
  first_seen TEXT, last_seen TEXT,
  normalized INTEGER DEFAULT 0,        -- 1 once the LLM pass has run on it
  canonical_question TEXT,             -- '' if not a genuine question/pain point
  embedding BLOB
);
CREATE TABLE IF NOT EXISTS question_groups(
  group_id INTEGER PRIMARY KEY AUTOINCREMENT, label TEXT, centroid BLOB, created_at TEXT
);
CREATE TABLE IF NOT EXISTS group_members(reddit_id TEXT PRIMARY KEY, group_id INTEGER);
CREATE TABLE IF NOT EXISTS group_rankings(
  run_date TEXT, group_id INTEGER, rank INTEGER, score REAL, mentions INTEGER, latest_date TEXT,
  PRIMARY KEY(run_date, group_id)
);
CREATE TABLE IF NOT EXISTS sov_answers(
  run_date TEXT, model TEXT, question_id TEXT, repeat_idx INTEGER, answer TEXT, brands TEXT,
  PRIMARY KEY(run_date, model, question_id, repeat_idx)
);
CREATE TABLE IF NOT EXISTS sov_citations(
  run_date TEXT, model TEXT, question_id TEXT, repeat_idx INTEGER, url TEXT, domain TEXT, title TEXT,
  PRIMARY KEY(run_date, model, question_id, repeat_idx, url)
);
CREATE TABLE IF NOT EXISTS sov_results(
  run_date TEXT, model TEXT, question_id TEXT, brand TEXT, votes INTEGER, repeats INTEGER, mentioned INTEGER,
  PRIMARY KEY(run_date, model, question_id, brand)
);
CREATE TABLE IF NOT EXISTS sov_summary(
  run_date TEXT, model TEXT, brand TEXT, answers_mentioning INTEGER, total_questions INTEGER,
  PRIMARY KEY(run_date, model, brand)
);
CREATE TABLE IF NOT EXISTS gap_checks(
  run_date TEXT, group_id INTEGER, pilgrim_mentioned INTEGER, PRIMARY KEY(run_date, group_id)
);
CREATE TABLE IF NOT EXISTS content_picks(
  run_date TEXT, rank INTEGER, group_id INTEGER, format TEXT, priority REAL, pilgrim_gap INTEGER,
  PRIMARY KEY(run_date, rank)
);
CREATE TABLE IF NOT EXISTS content_drafts(
  group_id INTEGER, format TEXT, title TEXT, body TEXT, created_date TEXT,
  PRIMARY KEY(group_id, format)
);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(path=None) -> sqlite3.Connection:
    path = path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(signals)")}
    if "source" not in cols:  # databases created before YouTube support
        conn.execute("ALTER TABLE signals ADD COLUMN source TEXT DEFAULT 'reddit'")
        conn.commit()
    return conn


def source_label(source: str | None, community: str | None) -> str:
    """Human label for where a signal came from, e.g. 'r/HaircareScience' or 'YouTube: <channel>'."""
    if source == "youtube":
        return f"YouTube: {community}"
    return f"r/{community}"


def set_meta(conn, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )
    conn.commit()


def get_meta(conn, key: str, default=None):
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row["value"] if row else default
