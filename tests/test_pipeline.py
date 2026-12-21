"""End-to-end checks in offline mock mode: idempotency, incremental ingest, grouping, claims lint."""
import csv
import importlib
import os
import sqlite3

import pytest


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("GEO_MOCK", "1")
    monkeypatch.setenv("GEO_DB", str(tmp_path / "geo.db"))
    monkeypatch.setenv("GEO_OUTPUT_DIR", str(tmp_path / "out"))
    import geo.config as config
    importlib.reload(config)
    config.settings.cache_clear()
    return tmp_path


def run(date, batch=0):
    from geo.run_weekly import main
    return main(["--mock", "--run-date", date, "--mock-batch", str(batch)])


def count(path, table):
    c = sqlite3.connect(path)
    n = c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    c.close()
    return n


def test_rerun_same_day_adds_nothing(env):
    assert run("2026-01-05") == 0
    snap = {t: count(env / "geo.db", t) for t in ("signals", "group_members", "sov_answers", "sov_summary", "sov_citations", "content_drafts")}
    assert run("2026-01-05") == 0
    assert snap == {t: count(env / "geo.db", t) for t in snap}


def test_second_week_adds_new_data_only(env):
    run("2026-01-05", batch=0)
    sig0, sov0 = count(env / "geo.db", "signals"), count(env / "geo.db", "sov_summary")
    run("2026-01-12", batch=1)
    assert count(env / "geo.db", "signals") == sig0 + 5          # only the 5 new posts
    assert count(env / "geo.db", "sov_summary") == sov0 * 2       # a new run_date set, old one untouched
    dates = {r[0] for r in sqlite3.connect(env / "geo.db").execute("SELECT DISTINCT run_date FROM sov_summary")}
    assert dates == {"2026-01-05", "2026-01-12"}


def test_group_ids_are_stable_and_questions_distinct(env):
    run("2026-01-05", batch=0)
    c = sqlite3.connect(env / "geo.db")
    before = dict(c.execute("SELECT group_id, label FROM question_groups"))
    run("2026-01-12", batch=1)
    c = sqlite3.connect(env / "geo.db")
    after = dict(c.execute("SELECT group_id, label FROM question_groups"))
    assert set(before) <= set(after)        # old groups keep their ids (new rosemary posts joined the old group)
    assert len(after) >= 7                  # the 8 themes + dandruff, minus merges: clearly more than a couple
    rows = list(csv.DictReader(open(env / "out" / "questions.csv", encoding="utf-8")))
    assert list(rows[0]) == ["group_id", "question", "mentions", "latest_date", "example_urls"]
    assert len({r["question"] for r in rows}) == len(rows)


def test_sov_csv_shape_and_majority_rule(env):
    run("2026-01-05")
    rows = list(csv.DictReader(open(env / "out" / "share_of_voice.csv", encoding="utf-8")))
    assert list(rows[0]) == ["run_date", "model", "brand", "answers_mentioning", "total_questions"]
    assert {r["brand"] for r in rows} == {"Pilgrim", "Minimalist", "Mamaearth", "The Derma Co", "Plum", "WOW Skin Science"}
    assert all(int(r["answers_mentioning"]) <= int(r["total_questions"]) == 40 for r in rows)


def test_content_is_lint_clean_and_sourced(env):
    run("2026-01-05")
    from geo.content import lint
    files = sorted((env / "out" / "content").glob("*.md"))
    assert len(files) == 3
    for f in files:
        t = f.read_text(encoding="utf-8")
        assert lint(t) == []
        assert "reddit.com" in t


def test_lint_catches_medical_claims():
    from geo.content import lint
    for bad in ["This serum cures hair fall", "regrows hair", "Guaranteed results", "clinically proven to stop hair fall",
                "helps treat hair loss", "permanently stops hair fall"]:
        assert lint(bad), bad
    assert lint("Formulated with rosemary and biotin to support healthier-looking hair.") == []


def test_brand_detection():
    from geo.sov import detect_brands
    got = detect_brands("Try Minimalist 10% Redensyl, Mama Earth onion oil, The Derma Co and Pilgrim. A minimalist routine is fine.")
    assert set(got) == {"Minimalist", "Mamaearth", "The Derma Co", "Pilgrim"}
    assert detect_brands("A minimalist routine with a plum smoothie") == ["Plum"]  # known weakness of the bare 'plum' alias


def test_ungrounded_runs_get_a_different_model_label(monkeypatch):
    import geo.config as config
    from geo import sov
    config.settings.cache_clear()
    assert sov.model_id().endswith("+google_search")
    monkeypatch.setenv("SOV_GROUNDING", "0")
    config.settings.cache_clear()
    assert sov.model_id().endswith("+no_search")
    config.settings.cache_clear()


def test_fallback_model_used_when_primary_overloaded(monkeypatch):
    from google.genai import errors
    from geo import llm as L
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    l = L.LLM()
    l.cfg = dict(l.cfg, gemini_min_interval_s=0, gemini_model="primary", gemini_fallback_models=["backup"])
    tried = []

    def make(model):
        def go():
            tried.append(model)
            if model == "primary":
                raise errors.ServerError(503, {"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}}, None)
            return "ok"
        return go

    assert l._with_fallback(make) == "ok"
    assert tried == ["primary"] * 3 + ["backup"]      # primary gets 3 quick tries, then fail over
    tried.clear()
    assert l._with_fallback(make) == "ok"
    assert tried == ["backup"]                          # later calls go straight to the model that worked


def test_failed_batch_is_skipped_still_grouped_and_finished_on_rerun(env):
    from geo import cluster, db, ingest
    from geo.llm import LLM
    conn = db.connect()
    ingest.run(conn, "2026-01-05")                      # 37 mock signals -> 2 batches of 25
    flaky_llm, calls = LLM(), {"n": 0}
    real = flaky_llm.generate_json

    def flaky(prompt):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("503 overloaded")
        return real(prompt)

    flaky_llm.generate_json = flaky
    with pytest.raises(RuntimeError, match="rerun to finish"):
        cluster.run(conn, flaky_llm)                    # stage reports failure...
    pending = lambda: conn.execute("SELECT COUNT(*) FROM signals WHERE normalized=0").fetchone()[0]
    assert pending() == 12                              # ...the bad batch is left for next time
    assert conn.execute("SELECT COUNT(*) FROM question_groups").fetchone()[0] > 0   # ...but the good batch is already grouped
    cluster.run(conn, LLM())                            # healthy rerun finishes the rest, no error
    assert pending() == 0


def test_reset_rebuilds_derived_data_but_keeps_raw_signals_and_sov_history(env):
    from geo import cluster, db
    assert run("2026-01-05") == 0
    conn = db.connect()
    n_sig = conn.execute("SELECT COUNT(*) FROM signals").fetchone()[0]
    n_sov = conn.execute("SELECT COUNT(*) FROM sov_summary").fetchone()[0]
    assert conn.execute("SELECT COUNT(*) FROM question_groups").fetchone()[0] > 0

    cluster.reset_derived(conn, "groups")
    assert conn.execute("SELECT COUNT(*) FROM question_groups").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM content_drafts").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM signals WHERE normalized=1").fetchone()[0] == n_sig   # rewrite kept
    assert run("2026-01-05") == 0                                                                    # regroups cleanly
    assert conn.execute("SELECT COUNT(*) FROM question_groups").fetchone()[0] > 0

    cluster.reset_derived(conn, "questions")
    assert conn.execute("SELECT COUNT(*) FROM signals WHERE normalized=0").fetchone()[0] == n_sig   # rewrite redone next run
    assert conn.execute("SELECT COUNT(*) FROM signals").fetchone()[0] == n_sig                       # raw data intact
    assert conn.execute("SELECT COUNT(*) FROM sov_summary").fetchone()[0] == n_sov                   # history intact


def test_rewrite_prompt_carries_video_title_for_comments_only():
    from geo.cluster import _item_line
    yt = {"reddit_id": "yt_1", "title": "Rosemary oil for hair growth", "source": "youtube", "kind": "comment", "text": "does this work?"}
    post = {"reddit_id": "t3_1", "title": "Is minoxidil safe?", "source": "reddit", "kind": "post", "text": "Is minoxidil safe?"}
    assert "context: 'Rosemary oil for hair growth'" in _item_line(yt)
    assert "context" not in _item_line(post)


def test_daily_quota_fails_fast_without_retrying(monkeypatch):
    from google.genai import errors
    from geo import llm as L
    monkeypatch.setattr(L.time, "sleep", lambda s: (_ for _ in ()).throw(AssertionError("must not wait")))
    l = L.LLM()
    l.cfg = dict(l.cfg, gemini_min_interval_s=0)
    calls = {"n": 0}

    def f():
        calls["n"] += 1
        raise errors.ClientError(429, {"error": {"code": 429, "message": "Embed content requests per day limit exceeded on Free Tier", "status": "RESOURCE_EXHAUSTED"}}, None)

    with pytest.raises(RuntimeError, match="DAILY"):
        l._call(f)
    assert calls["n"] == 1


def test_embeddings_are_saved_per_chunk_and_resume_after_a_failure(env, monkeypatch):
    from geo import cluster, db, ingest
    from geo.llm import LLM
    monkeypatch.setattr(cluster, "EMBED_CHUNK", 10)
    conn = db.connect()
    ingest.run(conn, "2026-01-05")
    llm, real, calls = LLM(), None, {"n": 0}
    real = llm.embed

    def flaky(texts):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("daily quota")
        return real(texts)

    llm.embed = flaky
    cluster.normalize_signals(conn, llm)
    done, err = cluster.embed_new(conn, llm)
    assert done == 20 and err and "daily quota" in err        # two chunks saved before the failure
    left = lambda: conn.execute("SELECT COUNT(*) FROM signals WHERE canonical_question<>'' AND embedding IS NULL").fetchone()[0]
    assert left() == 17
    llm.embed = real                                           # next day: quota is back
    done, err = cluster.embed_new(conn, llm)
    assert (done, err, left()) == (17, None, 0)
