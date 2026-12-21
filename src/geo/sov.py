"""Share of voice in Gemini answers (with Google Search grounding) for a FIXED buyer-question set.

Method (kept deliberately simple so it is repeatable):
  * the same versioned questions, verbatim, every run (config/buyer_questions.yaml)
  * each question is asked `sov_repeats` times at temperature 0
  * a brand "counts" for a question if it appears in a MAJORITY of the repeats (smooths search variance)
  * answers_mentioning = number of questions where the brand counts; total_questions = questions answered
  * cited sources (grounding chunks) are stored per answer so we can see which domains the model leans on
"""
from __future__ import annotations

import json
import logging
import re

from . import config
from .llm import LLM

log = logging.getLogger("geo.sov")


def compile_brands() -> list[dict]:
    out = []
    for b in config.brands()["brands"]:
        out.append({"name": b["name"], "is_own": b.get("is_own", False),
                    "rx": re.compile("|".join(f"(?:{a})" for a in b["aliases"]), re.I)})
    return out


def detect_brands(text: str, brands: list[dict] | None = None) -> list[str]:
    brands = brands or compile_brands()
    return [b["name"] for b in brands if b["rx"].search(text)]


def model_id() -> str:
    cfg = config.settings()
    return cfg["gemini_model"] + ("+google_search" if cfg.get("sov_grounding", True) else "+no_search")


def run(conn, llm: LLM, run_date: str) -> dict:
    cfg = config.settings()
    brands = compile_brands()
    questions = config.buyer_questions()
    model = model_id()
    repeats = cfg["sov_repeats"]
    asked = failed = 0

    for q in questions:
        for r in range(repeats):
            if conn.execute(
                "SELECT 1 FROM sov_answers WHERE run_date=? AND model=? AND question_id=? AND repeat_idx=?",
                (run_date, model, q["id"], r),
            ).fetchone():
                continue  # resume: never ask (or store) the same thing twice for a run date
            try:
                text, cites = llm.search_answer(q["text"])
            except Exception as exc:
                failed += 1
                log.warning("SoV call failed for %s #%d: %s", q["id"], r, str(exc)[:120])
                continue
            asked += 1
            conn.execute(
                "INSERT OR REPLACE INTO sov_answers VALUES(?,?,?,?,?,?)",
                (run_date, model, q["id"], r, text, json.dumps(detect_brands(text, brands))),
            )
            for c in cites:
                conn.execute(
                    "INSERT OR IGNORE INTO sov_citations VALUES(?,?,?,?,?,?,?)",
                    (run_date, model, q["id"], r, c["url"], c["domain"], c["title"]),
                )
            conn.commit()

    summarize(conn, run_date, model, [b["name"] for b in brands], questions, cfg["sov_max_failed_question_share"])
    return {"asked": asked, "failed": failed, "model": model}


def summarize(conn, run_date, model, brand_names, questions, max_failed_share) -> None:
    """Majority vote per question, then per-brand counts. Idempotent (replaces this run's rows)."""
    answered = 0
    conn.execute("DELETE FROM sov_results WHERE run_date=? AND model=?", (run_date, model))
    for q in questions:
        rows = conn.execute(
            "SELECT brands FROM sov_answers WHERE run_date=? AND model=? AND question_id=?", (run_date, model, q["id"])
        ).fetchall()
        if not rows:
            continue
        answered += 1
        lists = [set(json.loads(r["brands"])) for r in rows]
        n = len(lists)
        for b in brand_names:
            votes = sum(b in s for s in lists)
            conn.execute(
                "INSERT INTO sov_results VALUES(?,?,?,?,?,?,?)", (run_date, model, q["id"], b, votes, n, int(votes * 2 > n))
            )
    if (len(questions) - answered) / len(questions) > max_failed_share:
        conn.commit()
        raise RuntimeError(
            f"SoV incomplete: {answered}/{len(questions)} questions answered; summary not written. Rerun to resume."
        )
    conn.execute("DELETE FROM sov_summary WHERE run_date=? AND model=?", (run_date, model))
    for b in brand_names:
        cnt = conn.execute(
            "SELECT COALESCE(SUM(mentioned),0) c FROM sov_results WHERE run_date=? AND model=? AND brand=?",
            (run_date, model, b),
        ).fetchone()["c"]
        conn.execute("INSERT INTO sov_summary VALUES(?,?,?,?,?)", (run_date, model, b, cnt, answered))
    conn.commit()


def pilgrim_mentioned_for(llm: LLM, question: str, brands: list[dict], repeats: int = 1) -> bool:
    """Gap check for content selection: does Gemini mention Pilgrim for this community question?"""
    own = [b for b in brands if b["is_own"]][0]
    hits = 0
    for _ in range(repeats):
        text, _ = llm.search_answer(question)
        hits += bool(own["rx"].search(text))
    return hits * 2 > repeats
