"""Write the required deliverables to output/ from the database."""
from __future__ import annotations

import csv
import logging
import shutil

from . import config, rank
from .content import _slug, lint

log = logging.getLogger("geo.export")


def export_all(conn, run_date: str) -> dict:
    out = config.OUTPUT_DIR
    (out / "content").mkdir(parents=True, exist_ok=True)
    cfg = config.settings()

    # questions.csv: top N groups of the latest ranking
    rows = conn.execute(
        """SELECT r.group_id, g.label, r.mentions, r.latest_date FROM group_rankings r JOIN question_groups g ON g.group_id=r.group_id
           WHERE r.run_date=? ORDER BY r.rank LIMIT ?""",
        (run_date, cfg["top_n"]),
    ).fetchall()
    with open(out / "questions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group_id", "question", "mentions", "latest_date", "example_urls"])
        for r in rows:
            w.writerow([r["group_id"], r["label"], r["mentions"], r["latest_date"], " | ".join(rank.example_urls(conn, r["group_id"]))])

    # share_of_voice.csv: full history, one row per run x model x brand
    sov = conn.execute("SELECT * FROM sov_summary ORDER BY run_date, model, brand").fetchall()
    with open(out / "share_of_voice.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run_date", "model", "brand", "answers_mentioning", "total_questions"])
        for r in sov:
            w.writerow([r["run_date"], r["model"], r["brand"], r["answers_mentioning"], r["total_questions"]])

    # content/: the current picks (stale files from previous picks are removed)
    for old in (out / "content").glob("*.md"):
        old.unlink()
    picks = conn.execute(
        """SELECT p.rank, p.format, d.title, d.body FROM content_picks p JOIN content_drafts d ON d.group_id=p.group_id AND d.format=p.format
           WHERE p.run_date=? ORDER BY p.rank""",
        (run_date,),
    ).fetchall()
    for p in picks:
        assert not lint(p["body"]), "refusing to export a draft that fails the claims lint"
        (out / "content" / f"{p['rank']:02d}-{p['format']}-{_slug(p['title'])}.md").write_text(p["body"], encoding="utf-8")
    log.info("exported %d questions, %d sov rows, %d drafts to %s", len(rows), len(sov), len(picks), out)
    return {"questions": len(rows), "sov_rows": len(sov), "drafts": len(picks)}
