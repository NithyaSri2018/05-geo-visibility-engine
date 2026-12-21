"""YouTube source parsing and error handling, with the HTTP layer faked (no key or network needed)."""
import os
import sqlite3

import pytest

import geo.youtube as yt


class FakeResp:
    def __init__(self, status, payload):
        self.status_code, self._p, self.text = status, payload, str(payload)

    def json(self):
        return self._p


def comment(cid, text, likes=2, when="2026-12-01T10:00:00Z"):
    return {"snippet": {"totalReplyCount": 1, "topLevelComment": {"id": cid, "snippet": {
        "textDisplay": text, "likeCount": likes, "publishedAt": when}}}}


@pytest.fixture()
def fake_api(monkeypatch):
    monkeypatch.setenv("YOUTUBE_API_KEY", "test-key-not-real")
    calls = []

    def get(url, params=None, headers=None, timeout=None):
        calls.append((url, params, headers))
        if url.endswith("/search"):
            return FakeResp(200, {"items": [
                {"id": {"videoId": "vidA"}, "snippet": {"title": "Rosemary oil for hair growth review", "channelTitle": "ChanA"}},
                {"id": {"videoId": "vidB"}, "snippet": {"title": "Hair fall tips", "channelTitle": "ChanB"}},
            ]})
        if params["videoId"] == "vidA":
            return FakeResp(200, {"items": [
                comment("c1", "Does rosemary oil really work for hair growth?"),
                comment("c2", "Great video thanks!"),                      # no question mark -> dropped
                comment("c3", "What is the best car insurance?"),           # off-topic but under a hair video: passes the cheap filter
            ]})
        return FakeResp(403, {"error": {"errors": [{"reason": "commentsDisabled"}]}})  # skipped, not fatal

    monkeypatch.setattr(yt.requests, "get", get)
    return calls


CFG = {"youtube_lookback_days": 30, "youtube_videos_per_query": 5, "youtube_comment_pages": 1,
       "youtube_queries": ["hair fall"], "reddit_min_chars": 15}


def test_fetch_parses_filters_and_skips_disabled_comments(fake_api):
    items = yt.fetch_live(CFG, "hair|rosemary")
    # The cheap filter counts the video title as relevance (comments like "which is better for oily scalp?" have no
    # hair keyword of their own); genuinely off-topic comments such as c3 are dropped later by the LLM normaliser.
    assert [i["reddit_id"] for i in items] == ["yt_c1", "yt_c3"]
    i = items[0]
    assert i["source"] == "youtube" and i["subreddit"] == "ChanA"
    assert i["url"] == "https://www.youtube.com/watch?v=vidA&lc=c1"
    assert i["created_utc"] > 0 and i["score"] == 2


def test_api_key_is_sent_in_header_never_in_url(fake_api):
    yt.fetch_live(CFG, "hair|rosemary")
    for url, params, headers in fake_api:
        assert headers == {"x-goog-api-key": "test-key-not-real"}
        assert "key" not in params and "test-key" not in url


def test_quota_error_propagates(monkeypatch):
    monkeypatch.setenv("YOUTUBE_API_KEY", "k")
    monkeypatch.setattr(yt.requests, "get", lambda *a, **k: FakeResp(403, {"error": {"errors": [{"reason": "quotaExceeded"}]}}))
    with pytest.raises(yt.YouTubeError) as e:
        yt.fetch_live(CFG, "hair")
    assert e.value.reason == "quotaExceeded"


def test_ingest_with_no_credentials_fails_loudly_and_one_source_failing_keeps_the_other(monkeypatch, tmp_path):
    monkeypatch.setenv("GEO_MOCK", "")  # leave mock mode so real credential logic runs
    import importlib

    import geo.config as config
    importlib.reload(config)
    import geo.ingest as ingest
    importlib.reload(ingest)
    monkeypatch.setattr(config, "MOCK", False)
    for k in ("REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "YOUTUBE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    _, _, errors = ingest.collect()
    assert any("no data source configured" in e for e in errors)

    # Reddit creds present but broken; YouTube works -> YouTube items still collected, error still reported
    monkeypatch.setenv("REDDIT_CLIENT_ID", "x")
    monkeypatch.setenv("REDDIT_CLIENT_SECRET", "y")
    monkeypatch.setenv("YOUTUBE_API_KEY", "z")
    monkeypatch.setattr(ingest.reddit, "fetch_live", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("blocked")))
    monkeypatch.setattr(ingest.youtube, "fetch_live", lambda *a, **k: [{"reddit_id": "yt_1"}])
    items, counts, errors = ingest.collect()
    assert counts == {"youtube": 1} and len(items) == 1
    assert len(errors) == 1 and errors[0].startswith("reddit:")


def test_old_database_gets_source_column(tmp_path):
    from geo import db

    path = tmp_path / "old.db"
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE signals(reddit_id TEXT PRIMARY KEY, text TEXT)")
    c.commit()
    c.close()
    conn = db.connect(path)
    assert "source" in {r["name"] for r in conn.execute("PRAGMA table_info(signals)")}
