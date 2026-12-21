"""Normalise raw posts into canonical questions, embed them, and group them with stable group ids."""
from __future__ import annotations

import base64
import logging

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from . import config, db
from .llm import LLM

log = logging.getLogger("geo.cluster")

NORMALIZE_PROMPT = """You are cleaning up public comments and posts about hair fall / hair growth / hair care from Indian
shoppers (Reddit and YouTube; Hindi or Hinglish is possible). For each item decide whether it holds a genuine
question, worry or request for recommendations that a brand's content could answer. If yes, rewrite it as ONE
short, standalone, neutral English question (max 25 words). Keep the real concern and any named ingredient,
product or brand.

Rules:
- Items may have a `context` (the video or thread title). Use it to replace vague words such as "this", "it",
  "this product" with the specific product, ingredient or topic when the context makes it clear, e.g. context
  'Rosemary oil for hair growth' + 'does this work for men?' -> 'Does rosemary oil work for hair growth in men?'.
  If it is still unclear what "this" refers to and the question depends on it, use null.
- Comments addressed to the creator that are really about a product or topic become neutral questions:
  'What is your opinion on Minimalist hair serum?' -> 'Is Minimalist hair serum good?';
  'Can you review Wishcare serum?' -> 'Is Wishcare hair serum worth buying?'.
- Use null for: personal requests to the creator (clinic address, appointments, fees, consultations, "make a video
  on X", what the creator personally uses or buys), one person's personal medical case, greetings, praise, spam,
  giveaways, and anything not about hair, scalp or hair-care products.
- No usernames, no promotion.

Return ONLY a JSON list: [{{"id": "<id>", "question": "<question or null>"}}, ...] with one entry per item.

Items:
{items}
"""


def _vec(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32)


def _mu(conn):
    """Frozen mean embedding. Gemini embeddings are anisotropic: every hair question points mostly the same way
    (median cosine ~0.80), so raw cosine cannot tell groups apart and everything snowballs into one group.
    Subtracting the mean spreads them out. It is frozen on first use so stored group centroids stay comparable."""
    if not config.settings().get("cluster_center_embeddings", True):
        return None
    stored = db.get_meta(conn, "embed_mean")
    if stored:
        return np.frombuffer(base64.b64decode(stored), dtype=np.float32)
    rows = conn.execute("SELECT embedding FROM signals WHERE embedding IS NOT NULL").fetchall()
    if not rows:
        return None
    mu = np.vstack([_vec(r["embedding"]) for r in rows]).mean(axis=0).astype(np.float32)
    db.set_meta(conn, "embed_mean", base64.b64encode(mu.tobytes()).decode())
    return mu


def _space(b: bytes, mu) -> np.ndarray:
    """Stored raw embedding -> the (centred, unit-length) space used for all grouping maths."""
    v = _vec(b)
    if mu is None:
        return v
    v = v - mu
    return v / max(float(np.linalg.norm(v)), 1e-9)


def reset_derived(conn, level: str) -> None:
    """One-off maintenance (e.g. after changing the rewriter prompt or thresholds). Never touches raw signals or
    share-of-voice history. 'groups' regroups; 'questions' also re-runs the Gemini rewrite + embeddings."""
    for t in ("group_members", "question_groups", "group_rankings", "content_picks", "content_drafts", "gap_checks"):
        conn.execute(f"DELETE FROM {t}")
    conn.execute("DELETE FROM meta WHERE key='embed_mean'")
    if level == "questions":
        conn.execute("UPDATE signals SET normalized=0, canonical_question=NULL, embedding=NULL")
    conn.commit()
    log.warning("reset derived data (%s)", level)


def _item_line(r) -> str:
    # Comments (YouTube, Reddit replies) lose meaning without the video/thread title, so pass it as context.
    ctx = f" | context: {r['title'][:120]!r}" if (r["kind"] == "comment" or r["source"] == "youtube") and r["title"] else ""
    return f'- id: {r["reddit_id"]}{ctx} | text: {r["text"][:500]!r}'


def normalize_signals(conn, llm: LLM) -> tuple[int, int]:
    """LLM pass: raw text -> canonical question (or '' when it is not a real question).
    Returns (signals done, batches failed). A failed batch is left for the next run; three failures in a row
    mean the model is down, so stop early instead of burning minutes on retries."""
    cfg = config.settings()
    rows = conn.execute("SELECT reddit_id, text, title, source, kind FROM signals WHERE normalized=0 ORDER BY created_utc DESC").fetchall()
    done = failed = streak = 0
    for i in range(0, len(rows), cfg["normalize_batch"]):
        batch = rows[i : i + cfg["normalize_batch"]]
        items = "\n".join(_item_line(r) for r in batch)
        try:
            result = llm.generate_json(NORMALIZE_PROMPT.format(items=items))
            streak = 0
        except Exception as exc:
            failed += 1
            streak += 1
            log.warning("normalise batch %d failed, will retry next run: %s", i // cfg["normalize_batch"] + 1, str(exc)[:120])
            if streak >= 3:
                log.error("3 failed batches in a row; stopping normalisation early")
                break
            continue
        by_id = {str(x.get("id")): (x.get("question") or "") for x in result if isinstance(x, dict)}
        for r in batch:
            q = by_id.get(r["reddit_id"])
            if q is None:  # model skipped the item: leave unnormalised, retried next run
                continue
            conn.execute(
                "UPDATE signals SET normalized=1, canonical_question=? WHERE reddit_id=?", (str(q).strip(), r["reddit_id"])
            )
            done += 1
        conn.commit()
    log.info("normalised %d signals (%d batches failed)", done, failed)
    return done, failed


EMBED_CHUNK = 50


def embed_new(conn, llm: LLM) -> tuple[int, str | None]:
    """Embed canonical questions in chunks, saving each chunk. Returns (done, error). The free tier allows only
    1000 embedding requests/day, so a big backlog can take several days: every saved chunk is progress kept."""
    rows = conn.execute(
        "SELECT reddit_id, canonical_question FROM signals WHERE normalized=1 AND canonical_question<>'' AND embedding IS NULL"
    ).fetchall()
    done = 0
    for i in range(0, len(rows), EMBED_CHUNK):
        chunk = rows[i : i + EMBED_CHUNK]
        try:
            vecs = llm.embed([r["canonical_question"] for r in chunk])
        except Exception as exc:
            log.warning("embedding stopped after %d of %d: %s", done, len(rows), str(exc)[:120])
            return done, str(exc)[:160]
        for r, v in zip(chunk, vecs):
            conn.execute("UPDATE signals SET embedding=? WHERE reddit_id=?", (v.astype(np.float32).tobytes(), r["reddit_id"]))
        conn.commit()
        done += len(chunk)
    return done, None


def _load_centroids(conn):
    rows = conn.execute("SELECT group_id, centroid FROM question_groups WHERE centroid IS NOT NULL").fetchall()
    ids = [r["group_id"] for r in rows]
    mat = np.vstack([_vec(r["centroid"]) for r in rows]) if rows else np.zeros((0, 1), np.float32)
    return ids, mat


def assign_groups(conn) -> dict:
    """Join new signals to the nearest existing group (stable ids); cluster the rest into new groups."""
    cfg = config.settings()
    thr = cfg["cluster_assign_threshold"]
    rows = conn.execute(
        """SELECT s.reddit_id, s.embedding FROM signals s LEFT JOIN group_members m ON m.reddit_id=s.reddit_id
           WHERE s.embedding IS NOT NULL AND m.reddit_id IS NULL ORDER BY s.reddit_id"""
    ).fetchall()
    if not rows:
        return {"joined": 0, "new_groups": 0}

    mu = _mu(conn)
    gids, cents = _load_centroids(conn)
    joined, leftover = 0, []
    for r in rows:
        v = _space(r["embedding"], mu)
        if len(gids):
            sims = cents @ v
            j = int(np.argmax(sims))
            if sims[j] >= thr:
                conn.execute("INSERT OR REPLACE INTO group_members VALUES(?,?)", (r["reddit_id"], gids[j]))
                joined += 1
                continue
        leftover.append((r["reddit_id"], v))

    new_groups = 0
    if leftover:
        ids = [x[0] for x in leftover]
        mat = np.vstack([x[1] for x in leftover])
        if len(leftover) == 1:
            labels = np.array([0])
        else:
            labels = AgglomerativeClustering(
                n_clusters=None, metric="cosine", linkage="average", distance_threshold=cfg["cluster_new_distance"]
            ).fit_predict(mat)
        for lab in sorted(set(labels)):
            cur = conn.execute("INSERT INTO question_groups(label, created_at) VALUES(NULL, ?)", (db.now_iso(),))
            gid = cur.lastrowid
            new_groups += 1
            for rid, l in zip(ids, labels):
                if l == lab:
                    conn.execute("INSERT OR REPLACE INTO group_members VALUES(?,?)", (rid, gid))
    conn.commit()
    return {"joined": joined, "new_groups": new_groups}


def refresh_groups(conn, only: list[int] | None = None) -> None:
    """Recompute centroids + labels (the member question closest to the centroid) for every group (or `only`)."""
    mu = _mu(conn)
    groups = conn.execute("SELECT group_id FROM question_groups").fetchall()
    for g in groups:
        if only is not None and g["group_id"] not in only:
            continue
        mem = conn.execute(
            """SELECT s.reddit_id, s.canonical_question, s.embedding, s.score FROM group_members m
               JOIN signals s ON s.reddit_id=m.reddit_id WHERE m.group_id=? ORDER BY s.reddit_id""",
            (g["group_id"],),
        ).fetchall()
        if not mem:
            conn.execute("DELETE FROM question_groups WHERE group_id=?", (g["group_id"],))
            continue
        mat = np.vstack([_space(m["embedding"], mu) for m in mem])
        c = mat.mean(axis=0)
        c = c / max(np.linalg.norm(c), 1e-9)
        best = int(np.argmax(mat @ c))
        conn.execute(
            "UPDATE question_groups SET centroid=?, label=? WHERE group_id=?",
            (c.astype(np.float32).tobytes(), mem[best]["canonical_question"], g["group_id"]),
        )
    conn.commit()


def merge_close_groups(conn) -> int:
    """Merge near-duplicate groups so the final list is made of distinct questions."""
    thr = config.settings()["cluster_merge_threshold"]
    merged = 0
    while True:
        gids, cents = _load_centroids(conn)
        if len(gids) < 2:
            break
        sims = cents @ cents.T
        np.fill_diagonal(sims, -1)
        i, j = np.unravel_index(np.argmax(sims), sims.shape)
        if sims[i, j] < thr:
            break
        sizes = {g: conn.execute("SELECT COUNT(*) FROM group_members WHERE group_id=?", (g,)).fetchone()[0] for g in (gids[i], gids[j])}
        keep, drop = sorted((gids[i], gids[j]), key=lambda g: (-sizes[g], g))
        conn.execute("UPDATE group_members SET group_id=? WHERE group_id=?", (keep, drop))
        conn.execute("DELETE FROM question_groups WHERE group_id=?", (drop,))
        refresh_groups(conn, only=[keep])
        merged += 1
    return merged


def run(conn, llm: LLM) -> dict:
    done, failed = normalize_signals(conn, llm)
    embedded, embed_err = embed_new(conn, llm)
    stats = {"normalized": done, "failed_batches": failed, "embedded": embedded}
    stats.update(assign_groups(conn))  # group whatever is ready, even after failures, so outputs stay usable
    refresh_groups(conn)
    stats["merged"] = merge_close_groups(conn)
    stats["groups"] = conn.execute("SELECT COUNT(*) FROM question_groups").fetchone()[0]
    stats["pending"] = conn.execute("SELECT COUNT(*) FROM signals WHERE normalized=0").fetchone()[0]
    stats["pending_embeddings"] = conn.execute(
        "SELECT COUNT(*) FROM signals WHERE normalized=1 AND canonical_question<>'' AND embedding IS NULL").fetchone()[0]
    log.info("cluster: %s", stats)
    if embed_err:
        raise RuntimeError(f"embedding incomplete ({stats['pending_embeddings']} questions still to embed): {embed_err} ({stats})")
    if failed:
        raise RuntimeError(f"{failed} batch(es) failed on Gemini errors; {stats['pending']} signals still pending: rerun to finish ({stats})")
    return stats
