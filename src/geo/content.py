"""Pick the question groups worth creating content for, and draft the best ones (no medical claims)."""
from __future__ import annotations

import logging
import math
import re

from . import config, db, rank, sov
from .llm import LLM

log = logging.getLogger("geo.content")

FORMATS = ["faq", "blog", "comparison"]

# Hard compliance lint. A draft containing any of these is rejected (regenerated, then dropped).
BANNED = [
    r"\bcures?\b", r"\bcured\b", r"\bcuring\b", r"\bheals?\b", r"\bremed(y|ies)\b", r"\bregrows?\b", r"\bregrow(s|n|th|ing)?\b",
    r"\bre-?grow", r"\bguarantee[sd]?\b", r"\bpermanent(ly)?\b", r"\bstops? (your )?hair (fall|loss)\b",
    r"\b(treat|treats|treating|treatment for) (hair ?loss|baldness|alopecia|hair ?fall)\b", r"\breverse[sd]? (hair ?loss|baldness)\b",
    r"\bclinically proven\b", r"\bFDA[- ]approved\b", r"\b100% (effective|results)\b", r"\bbaldness\b.*\b(fix|solve|eliminate)",
    r"\beliminates? hair ?(fall|loss)\b", r"\bprevents? (hair ?loss|baldness)\b", r"\bmedical(ly)?\b.*\b(proven|grade)\b",
]
BANNED_RX = [re.compile(p, re.I) for p in BANNED]

DRAFT_PROMPT = """You are a content writer for Pilgrim (discoverpilgrim.com), an Indian beauty brand. Write a {fmt_desc}
that answers a real question Indian shoppers keep asking on Reddit.

QUESTION: {question}

WHAT PEOPLE ACTUALLY SAY (real Reddit threads / YouTube comments; use these to understand the worry, never quote usernames):
{threads}

PILGRIM HAIR PRODUCTS you may mention (name + link + key ingredients; do not invent other facts):
{products}

STRICT RULES
- Cosmetic, ingredient-science framing only. Say things like "formulated with", "may help support the look of fuller, healthier-looking hair", "is commonly used in hair-care products", "many people find".
- NO medical claims. Never say or imply cure, treat, heal, regrow, reverse, stop or prevent hair loss/baldness, "guaranteed", "permanent", "clinically proven", "FDA approved", or promise results or timelines.
- Be honest: hair fall has many causes (stress, nutrition, hormones, thyroid, postpartum, medication, hard water). Say that products have limits and recommend seeing a dermatologist/trichologist for sudden, patchy or persistent hair loss. Mention that minoxidil/finasteride are prescription-level decisions for a doctor.
- Do not disparage competitors; if comparing, compare product TYPES or ingredients fairly, not brands.
- No invented statistics, studies or percentages. Only cite ingredient percentages shown in the product names above.
- Natural, helpful tone, Indian context (monsoon, hard water, oiling habits) where relevant. Plain English.
- Format: markdown. Start with a single `# Title` line. Do NOT add a sources section (it is added separately).

FORMAT: {fmt_rules}
"""

FMT = {
    "faq": ("FAQ page section", "5-6 questions as `## ` headings (the first is the main question, answered in 2-3 sentences up front for AI assistants to quote), each with a concise answer of 2-4 sentences. End with a short 'When to see a doctor' item."),
    "blog": ("blog post section (~450-600 words)", "An intro paragraph that answers the question directly, 3 short `## ` subsections (what's going on / what ingredients are used and why / how to use them in a routine), and a short closing. One natural mention of 1-2 Pilgrim products with links."),
    "comparison": ("comparison guide (~400-550 words)", "Compare the main options people are weighing (e.g. oil vs serum vs shampoo, or ingredient A vs B), include a markdown table with columns Option | What it is | Best for | Things to keep in mind, then a short 'how to choose' section. Mention Pilgrim products only where they fit, with links."),
}

COMPARE_HINT = re.compile(r"\b(vs\.?|versus|better than|which is better|compare[sd]?|comparison|difference between|alternatives?)\b|minimalist|mamaearth|derma co|plum goodness|wow skin", re.I)


def lint(text: str) -> list[str]:
    return [m.group(0) for rx in BANNED_RX if (m := rx.search(text))]


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60]


def select(conn, llm: LLM, run_date: str) -> list[dict]:
    """Priority = recency-weighted demand x (1.5 if Gemini does not mention Pilgrim for the question)."""
    cfg = config.settings()
    brands = sov.compile_brands()
    cands = conn.execute(
        """SELECT r.group_id, r.score, r.mentions, g.label FROM group_rankings r JOIN question_groups g ON g.group_id=r.group_id
           WHERE r.run_date=? ORDER BY r.rank LIMIT ?""",
        (run_date, cfg["content_candidates"]),
    ).fetchall()
    if not cands:
        return []
    top = max(c["score"] for c in cands) or 1.0
    scored = []
    for c in cands:
        row = conn.execute("SELECT pilgrim_mentioned FROM gap_checks WHERE run_date=? AND group_id=?", (run_date, c["group_id"])).fetchone()
        if row is None:
            try:
                present = sov.pilgrim_mentioned_for(llm, c["label"], brands)
            except Exception as exc:
                log.warning("gap check failed for group %s: %s", c["group_id"], exc)
                present = False
            conn.execute("INSERT OR REPLACE INTO gap_checks VALUES(?,?,?)", (run_date, c["group_id"], int(present)))
            conn.commit()
        else:
            present = bool(row["pilgrim_mentioned"])
        gap = not present
        scored.append({"group_id": c["group_id"], "label": c["label"], "gap": gap,
                       "priority": round((c["score"] / top) * (1.5 if gap else 1.0), 4)})
    scored.sort(key=lambda x: -x["priority"])
    picks = scored[: cfg["content_picks"]]

    # Spread across formats: the best comparison-style question gets the comparison, the rest FAQ/blog.
    fmts = list(FORMATS)
    comp = next((p for p in picks if COMPARE_HINT.search(p["label"])), picks[-1] if len(picks) == len(fmts) else None)
    if comp:
        comp["format"] = "comparison"
        fmts.remove("comparison")
    for p in picks:
        if "format" not in p:
            p["format"] = fmts.pop(0) if fmts else "faq"

    conn.execute("DELETE FROM content_picks WHERE run_date=?", (run_date,))
    for i, p in enumerate(picks, 1):
        conn.execute("INSERT INTO content_picks VALUES(?,?,?,?,?,?)", (run_date, i, p["group_id"], p["format"], p["priority"], int(p["gap"])))
    conn.commit()
    return picks


def _threads(conn, gid: int) -> tuple[str, list[tuple[str, str]]]:
    rows = conn.execute(
        """SELECT s.title, s.text, s.url, s.source, s.subreddit, s.created_date FROM group_members m JOIN signals s ON s.reddit_id=m.reddit_id
           WHERE m.group_id=? ORDER BY s.score DESC, s.created_utc DESC LIMIT 5""",
        (gid,),
    ).fetchall()
    summary = "\n".join(f"- ({db.source_label(r['source'], r['subreddit'])}, {r['created_date']}) {r['text'][:350]!r}" for r in rows)
    return summary, [(r["title"] or r["url"], r["url"]) for r in rows]


def _products() -> str:
    b = config.brands()
    return "\n".join(f"- {p['name']} — {p['url']} — ingredients: {', '.join(p['key_ingredients'])}" for p in b["pilgrim_products"])


def draft(conn, llm: LLM, pick: dict, run_date: str) -> dict | None:
    gid, fmt = pick["group_id"], pick["format"]
    existing = conn.execute("SELECT title, body FROM content_drafts WHERE group_id=? AND format=?", (gid, fmt)).fetchone()
    if existing:
        return {"title": existing["title"], "body": existing["body"]}

    desc, rules = FMT[fmt]
    threads, links = _threads(conn, gid)
    prompt = DRAFT_PROMPT.format(fmt_desc=desc, fmt_rules=rules, question=pick["label"], threads=threads, products=_products())
    body, issues = "", []
    for attempt in range(3):
        extra = f"\n\nYour previous draft was REJECTED for these phrases: {issues}. Rewrite without them or any synonym of them." if issues else ""
        body = llm.generate_text(prompt + extra).strip()
        issues = lint(body)
        if not issues:
            break
        log.warning("draft for group %s failed lint (%s), attempt %d", gid, issues, attempt + 1)
    if issues:
        log.error("dropping draft for group %s: lint still failing: %s", gid, issues)
        return None

    title_m = re.match(r"#\s+(.+)", body)
    title = title_m.group(1).strip() if title_m else pick["label"]
    src = "\n".join(f"- [{t}]({u})" for t, u in links)
    body += (
        f"\n\n---\n\n**Source discussions** (what real shoppers asked on Reddit and YouTube: this draft answers the question \"{pick['label']}\")\n\n{src}\n"
    )
    assert not lint(body), "lint must also pass on the final document"
    conn.execute("INSERT OR REPLACE INTO content_drafts VALUES(?,?,?,?,?)", (gid, fmt, title, body, run_date))
    conn.commit()
    return {"title": title, "body": body}


def run(conn, llm: LLM, run_date: str) -> dict:
    picks = select(conn, llm, run_date)
    made = [p for p in picks if draft(conn, llm, p, run_date)]
    return {"picked": len(picks), "drafted": len(made)}
