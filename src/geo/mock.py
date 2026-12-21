"""Offline stand-ins for Reddit + Gemini, ONLY for tests / `--mock` demos.

Everything here is synthetic. Mock mode writes to data/mock/ (see config.py), never to the real
database or output/, so none of this data can leak into the deliverables.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

# theme -> paraphrases that share vocabulary (so hashed bag-of-words vectors cluster them)
THEMES = {
    "rosemary": [
        "Does rosemary oil actually work for hair growth?",
        "Is rosemary oil good for hair growth or just hype?",
        "Anyone tried rosemary oil for hair growth, does it work?",
        "Rosemary oil for hair growth: worth it or not?",
        "How long does rosemary oil take for hair growth?",
    ],
    "postpartum": [
        "How to reduce postpartum hair fall, so much hair fall after delivery?",
        "Hair fall after pregnancy delivery, what helps with postpartum hair fall?",
        "Postpartum hair fall is scary, any tips for hair fall after delivery?",
        "Is postpartum hair fall normal and when does it stop?",
        "Which shampoo is good for postpartum hair fall after delivery?",
    ],
    "minoxidil": [
        "Is minoxidil safe for long term use for hair loss?",
        "Minoxidil side effects, is minoxidil safe for hair loss?",
        "Should I start minoxidil for hair loss, is it safe?",
        "Minoxidil for men hair loss safe or not, side effects?",
        "Can women use minoxidil safely for hair loss?",
    ],
    "shampoo": [
        "Best anti hair fall shampoo in India under 500?",
        "Which anti hair fall shampoo is best in India?",
        "Looking for best shampoo for hair fall in India, suggestions?",
        "Good anti hair fall shampoo in India, budget under 500?",
        "Anyone using an anti hair fall shampoo in India that actually works?",
    ],
    "hardwater": [
        "How to deal with hard water hair fall in Bangalore?",
        "Hard water is causing my hair fall, what should I do about hard water?",
        "Does hard water cause hair fall and how to fix hard water damage?",
        "Hair fall because of hard water, shower filter or shampoo?",
    ],
    "onion": [
        "Does onion oil reduce hair fall or is it a myth?",
        "Onion oil for hair fall, does onion oil really work?",
        "Is onion hair oil good for hair fall, smell is terrible?",
        "Onion oil vs rosemary oil for hair fall which one is better?",
    ],
    "serum": [
        "Is a hair growth serum with redensyl worth buying?",
        "Does redensyl hair growth serum work, worth the money?",
        "Redensyl serum for hair growth results after 3 months?",
        "Minoxidil vs redensyl serum for hair growth, which is better?",
    ],
    "biotin": [
        "Do biotin tablets help hair fall or is it a waste of money?",
        "Biotin supplements for hair fall, do biotin tablets work?",
        "Should I take biotin tablets for hair fall and thinning?",
    ],
}


def mock_signals() -> list[dict]:
    """Batch 0 = first run's posts; batch 1 adds new posts later (to test incremental ingest)."""
    batch = int(os.environ.get("GEO_MOCK_BATCH", "0"))
    now = int(time.time())
    out, n = [], 0
    for ti, (theme, qs) in enumerate(THEMES.items()):
        for qi, q in enumerate(qs):
            n += 1
            out.append({
                "reddit_id": f"t3_mock{n:03d}", "source": "reddit", "kind": "post", "subreddit": "MockHair", "title": q, "text": q,
                "url": f"https://www.reddit.com/r/MockHair/comments/mock{n:03d}/synthetic/",
                "created_utc": now - (ti * 3 + qi * 2 + 1) * 86400, "score": (n * 7) % 40, "num_comments": n % 9,
            })
    for i, q in enumerate(["Does rosemary oil work for hair growth? Tried it two months, nothing so far?",
                           "Which anti hair fall shampoo is best in India for oily scalp?"]):
        out.append({
            "reddit_id": f"yt_mock{i}", "source": "youtube", "kind": "comment", "subreddit": "MockChannel",
            "title": "Synthetic hair video", "text": q, "url": f"https://www.youtube.com/watch?v=MOCK{i}&lc=mockc{i}",
            "created_utc": now - (i + 1) * 86400, "score": 3, "num_comments": 0,
        })
    if batch >= 1:
        extra = [("rosemary", "Rosemary oil for hair growth, how often should it be applied?"),
                 ("rosemary", "Is rosemary oil for hair growth safe for sensitive scalp?"),
                 ("shampoo", "Is there any anti hair fall shampoo in India that is sulphate free?"),
                 ("dandruff", "Dandruff and hair fall together, which anti dandruff shampoo should I use?"),
                 ("dandruff", "Anti dandruff shampoo for dandruff and hair fall in monsoon?")]
        for i, (_, q) in enumerate(extra):
            n += 1
            out.append({
                "reddit_id": f"t3_mock{n:03d}", "source": "reddit", "kind": "post", "subreddit": "MockHair", "title": q, "text": q,
                "url": f"https://www.reddit.com/r/MockHair/comments/mock{n:03d}/synthetic/",
                "created_utc": now - i * 86400, "score": 5, "num_comments": 2,
            })
    return out


_HV = HashingVectorizer(n_features=1024, alternate_sign=False, norm="l2", ngram_range=(1, 2),
                        stop_words="english", token_pattern=r"(?u)\b[a-z][a-z]+\b")


def embed(texts: list[str]) -> np.ndarray:
    return _HV.transform([t.lower() for t in texts]).toarray().astype(np.float32)


def generate_json(prompt: str):
    ids = re.findall(r"- id: (\S+)(?: \| context: '.*?')? \| text: '(.*?)'$", prompt, re.M)
    return [{"id": i, "question": t.replace("\\'", "'")} for i, t in ids]


def generate_text(prompt: str) -> str:
    q = re.search(r"QUESTION: (.+)", prompt).group(1).strip()
    return (
        f"# {q}\n\nThis is a synthetic MOCK draft used only for pipeline tests.\n\n"
        "## What people ask\n\nMany shoppers wonder about this, and hair fall can have several causes. "
        "Ingredients such as rosemary and biotin are commonly used in hair-care products that are formulated "
        "to support the look of healthier-looking hair. For sudden or patchy hair loss, see a dermatologist.\n"
    )


def search_answer(question: str) -> tuple[str, list[dict]]:
    brands = ["Pilgrim", "Minimalist", "Mamaearth", "The Derma Co", "Plum", "WOW Skin Science", "Dove", "Head & Shoulders"]
    h = int(hashlib.md5(question.encode()).hexdigest(), 16)
    chosen = [b for i, b in enumerate(brands) if (h >> i) & 1][:5] or ["Mamaearth"]
    text = f"For '{question}', popular options include " + ", ".join(chosen) + "."
    domains = ["reddit.com", "nykaa.com", "healthline.com", "discoverpilgrim.com", "beminimalist.co"]
    cites = [{"url": f"https://example.invalid/{d}/{h % 997}", "title": d, "domain": d} for d in domains[: 1 + h % 4]]
    return text, cites
