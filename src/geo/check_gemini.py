"""Smoke-test every Gemini feature the pipeline uses, with the currently configured models.

    python -m geo.check_gemini            # test JSON, text, grounded search, embeddings
    python -m geo.check_gemini --list     # list models your key can use and what each supports
    python -m geo.check_gemini --try-models a,b,c   # test Search grounding on several models (quotas differ per model)
Set GEMINI_MODEL / EMBEDDING_MODEL (env vars) to try other models without editing files.
"""
from __future__ import annotations

import os
import sys


def main() -> int:
    from . import config
    from .llm import LLM
    from .sov import detect_brands

    llm = LLM()
    llm.cfg = dict(llm.cfg, gemini_max_retries=1)  # a smoke test should fail fast, not back off for a minute
    if "--try-models" in sys.argv:
        # python -m geo.check_gemini --try-models gemini-3.5-flash,gemini-3.1-flash-lite  -> which models allow grounding?
        for name in sys.argv[sys.argv.index("--try-models") + 1].split(","):
            llm.cfg = dict(llm.cfg, gemini_model=name.strip())
            try:
                text, cites = llm.search_answer("What is the best shampoo for hair fall in India?")
                print(f"PASS  {name:28s} grounding ok: {len(text)} chars, {len(cites)} citations")
            except Exception as exc:
                print(f"FAIL  {name:28s} {str(exc)[:110]}")
        return 0
    if "--list" in sys.argv:
        for m in llm._get_client().models.list():
            actions = ",".join(m.supported_actions or [])
            if "gemini" in m.name.lower() or "embed" in m.name.lower():
                print(f"{m.name:60s} {actions}")
        return 0

    cfg = config.settings()
    print(f"generation model: {cfg['gemini_model']}\nembedding model:  {cfg['embedding_model']}\n")
    results = []

    def check(name, fn):
        try:
            print(f"PASS  {name}: {fn()}")
            results.append(True)
        except Exception as exc:
            print(f"FAIL  {name}: {str(exc)[:300]}")
            results.append(False)

    check("JSON output", lambda: llm.generate_json('Return exactly this JSON: [{"id": "a", "question": "ok?"}]'))
    check("plain text", lambda: llm.generate_text("Say hello in five words.")[:60])

    def grounded():
        text, cites = llm.search_answer("What is the best shampoo for hair fall in India?")
        return f"{len(text)} chars, {len(cites)} citations {[c['domain'] for c in cites][:4]}, brands seen: {detect_brands(text)}"

    check("Google Search grounding", grounded)
    check("embeddings", lambda: f"matrix shape {llm.embed(['hair fall shampoo', 'rosemary oil']).shape}")
    print("\nAll good." if all(results) else "\nSome checks failed: fix the model names (see --list) before running the pipeline.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
