"""Rank question groups by how often and how recently they come up."""
from __future__ import annotations

from datetime import datetime, timezone

from . import config

KEEP = 100  # rankings stored per run (export shows top_n)


def compute_ranking(conn, run_date: str) -> int:
    cfg = config.settings()
    now = datetime.now(timezone.utc).timestamp()
    rows = conn.execute(
        """SELECT m.group_id, s.created_utc FROM group_members m JOIN signals s ON s.reddit_id=m.reddit_id"""
    ).fetchall()
    agg: dict[int, dict] = {}
    for r in rows:
        age_days = max(0.0, (now - r["created_utc"]) / 86400)
        a = agg.setdefault(r["group_id"], {"mentions": 0, "score": 0.0, "latest": 0})
        a["mentions"] += 1
        a["score"] += 0.5 ** (age_days / cfg["half_life_days"])  # each mention decays by half every half_life days
        a["latest"] = max(a["latest"], r["created_utc"])
    ranked = sorted(agg.items(), key=lambda kv: (-kv[1]["score"], -kv[1]["mentions"], kv[0]))[:KEEP]

    conn.execute("DELETE FROM group_rankings WHERE run_date=?", (run_date,))
    for rank, (gid, a) in enumerate(ranked, 1):
        conn.execute(
            "INSERT INTO group_rankings VALUES(?,?,?,?,?,?)",
            (run_date, gid, rank, round(a["score"], 4), a["mentions"],
             datetime.fromtimestamp(a["latest"], timezone.utc).strftime("%Y-%m-%d")),
        )
    conn.commit()
    return len(ranked)


def example_urls(conn, group_id: int, n: int = 3) -> list[str]:
    rows = conn.execute(
        """SELECT s.url FROM group_members m JOIN signals s ON s.reddit_id=m.reddit_id
           WHERE m.group_id=? ORDER BY s.score DESC, s.created_utc DESC LIMIT ?""",
        (group_id, n),
    ).fetchall()
    return [r["url"] for r in rows]
