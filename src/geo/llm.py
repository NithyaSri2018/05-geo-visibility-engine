"""Thin Gemini wrapper: JSON generation, grounded (Google Search) answers, embeddings.

Uses the official google-genai SDK with a GEMINI_API_KEY. Rate-limited and retried because the
free tier is ~15 requests/minute. In GEO_MOCK=1 mode it delegates to deterministic offline stubs.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from urllib.parse import urlparse

import numpy as np

from . import config

log = logging.getLogger("geo.llm")


def _domain(uri: str, title: str | None) -> str:
    # Grounding URIs are Google redirect links; the chunk title is normally the site's domain.
    if title and re.fullmatch(r"[\w.-]+\.[a-z]{2,}", title.strip(), re.I):
        return title.strip().lower().removeprefix("www.")
    host = urlparse(uri).netloc.lower().removeprefix("www.")
    return title.strip().lower() if title else host


class LLM:
    def __init__(self):
        self.cfg = config.settings()
        self.mock = config.MOCK
        self._last_call = 0.0
        self._client = None
        self._active = 0  # index of the model that last worked (0 = configured primary)

    # ---- internals -------------------------------------------------------------
    def _get_client(self):
        if self._client is None:
            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("GEMINI_API_KEY is not set")
            from google import genai

            self._client = genai.Client(api_key=key)
        return self._client

    def _call(self, fn, tries=None):
        """Throttle + retry with exponential backoff (429/5xx are common on the free tier)."""
        tries = tries or self.cfg["gemini_max_retries"]
        for attempt in range(tries):
            wait = self.cfg["gemini_min_interval_s"] - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            try:
                self._last_call = time.time()
                return fn()
            except Exception as exc:  # SDK raises several error classes
                code = getattr(exc, "code", None)
                if code == 429 and "per day" in str(exc).lower():
                    # A per-day cap cannot clear by waiting a minute; stop now so progress is saved and the next run resumes.
                    raise RuntimeError("Gemini DAILY free-tier quota exhausted (resets after ~24h; embeddings allow 1000 requests/day). "
                                       "Progress so far is saved: rerun later to continue.") from None
                # Only rate limits, server errors and network hiccups are worth retrying. A 400/401/403/404
                # (bad key, retired model, bad request) can never succeed, so fail fast with a useful hint.
                if isinstance(code, int) and code not in (408, 429) and code < 500:
                    hint = ""
                    if code == 404:
                        hint = (f" The configured model may be retired for new users: run `python -m geo.check_gemini --list` "
                                f"and set GEMINI_MODEL / EMBEDDING_MODEL (or config/settings.yaml).")
                    raise RuntimeError(f"Gemini request rejected ({code}): {str(exc)[:200]}.{hint}") from None
                if attempt == tries - 1:
                    raise
                delay = min(60, 5 * 2**attempt)
                log.warning("Gemini call failed (%s); retry %d/%d in %ds", str(exc)[:120], attempt + 1, tries - 1, delay)
                time.sleep(delay)

    def _with_fallback(self, make):
        """Run make(model)() on the preferred model; if it keeps failing (overloaded, quota, retired), try the
        configured fallback models. The last model that worked is tried first on later calls. Used only for
        rewriting/drafting, never for share-of-voice measurement (that must stay on one fixed model)."""
        models = [self.cfg["gemini_model"]] + [m for m in self.cfg.get("gemini_fallback_models", []) if m != self.cfg["gemini_model"]]
        order = models[self._active :] + models[: self._active]
        last_exc = None
        for i, model in enumerate(order):
            more = i < len(order) - 1
            try:
                out = self._call(make(model), tries=3 if more else None)  # fail over sooner when a fallback exists
                if model != models[self._active]:
                    log.warning("using fallback model %s", model)
                    self._active = models.index(model)
                return out
            except Exception as exc:
                last_exc = exc
                if more:
                    log.warning("model %s failed (%s); trying %s", model, str(exc)[:80], order[i + 1])
        raise last_exc

    # ---- public API ------------------------------------------------------------
    def generate_json(self, prompt: str):
        if self.mock:
            from . import mock

            return mock.generate_json(prompt)
        from google.genai import types

        def make(model):
            def go():
                r = self._get_client().models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"),
                )
                return json.loads(r.text)

            return go

        return self._with_fallback(make)

    def generate_text(self, prompt: str) -> str:
        if self.mock:
            from . import mock

            return mock.generate_text(prompt)
        from google.genai import types

        def make(model):
            def go():
                r = self._get_client().models.generate_content(
                    model=model, contents=prompt, config=types.GenerateContentConfig(temperature=0.3)
                )
                if not r.text:
                    raise RuntimeError("empty response")
                return r.text

            return go

        return self._with_fallback(make)

    def search_answer(self, question: str) -> tuple[str, list[dict]]:
        """Answer like an AI assistant, with Google Search grounding unless sov_grounding is off. Returns (text, citations)."""
        if self.mock:
            from . import mock

            return mock.search_answer(question)
        from google.genai import types

        def go():
            r = self._get_client().models.generate_content(
                model=self.cfg["gemini_model"],
                contents=question,
                config=types.GenerateContentConfig(
                    temperature=0,
                    **({"tools": [types.Tool(google_search=types.GoogleSearch())]} if self.cfg.get("sov_grounding", True) else {}),
                ),
            )
            if not r.text:
                raise RuntimeError("empty/blocked response")
            cites, seen = [], set()
            gm = r.candidates[0].grounding_metadata if r.candidates else None
            for ch in (gm.grounding_chunks or []) if gm else []:
                web = getattr(ch, "web", None)
                if web and web.uri and web.uri not in seen:
                    seen.add(web.uri)
                    cites.append({"url": web.uri, "title": web.title or "", "domain": _domain(web.uri, web.title)})
            return r.text, cites

        return self._call(go)

    def embed(self, texts: list[str]) -> np.ndarray:
        if self.mock:
            from . import mock

            return mock.embed(texts)
        out = []
        for i in range(0, len(texts), 50):
            batch = texts[i : i + 50]

            def go(batch=batch):
                from google.genai import types

                r = self._get_client().models.embed_content(
                    model=self.cfg["embedding_model"],
                    contents=batch,
                    config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY"),
                )
                return [e.values for e in r.embeddings]

            out.extend(self._call(go))
        arr = np.asarray(out, dtype=np.float32)
        return arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9, None)
