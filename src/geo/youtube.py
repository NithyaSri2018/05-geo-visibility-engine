"""YouTube comments through the official YouTube Data API v3 (API key, read-only public data)."""
from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timedelta, timezone

import requests

log = logging.getLogger("geo.youtube")
API = "https://www.googleapis.com/youtube/v3"
SKIP_REASONS = {"commentsDisabled", "videoNotFound", "forbidden", "videoChartNotFound"}


class YouTubeError(Exception):
    def __init__(self, status: int, reason: str, detail: str = ""):
        super().__init__(f"YouTube API {status} {reason} {detail}".strip())
        self.status, self.reason = status, reason


def _get(path: str, params: dict) -> dict:
    # The key goes in a header, never the URL, so it cannot leak through logged URLs or exceptions.
    try:
        r = requests.get(f"{API}/{path}", params=params, headers={"x-goog-api-key": os.environ["YOUTUBE_API_KEY"]}, timeout=30)
    except requests.RequestException as exc:
        raise YouTubeError(0, "network", type(exc).__name__) from None
    if r.status_code != 200:
        reason = ""
        try:
            reason = r.json()["error"]["errors"][0]["reason"]
        except Exception:
            pass
        raise YouTubeError(r.status_code, reason, r.text[:160].replace("\n", " "))
    return r.json()


def _epoch(ts: str) -> int:
    return int(datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp())


def fetch_live(cfg: dict, relevance_regex: str) -> list[dict]:
    relevant = re.compile(relevance_regex, re.I)
    after = (datetime.now(timezone.utc) - timedelta(days=cfg["youtube_lookback_days"])).strftime("%Y-%m-%dT%H:%M:%SZ")

    videos: dict[str, tuple[str, str]] = {}
    for q in cfg["youtube_queries"]:
        data = _get("search", {
            "part": "snippet", "q": q, "type": "video", "maxResults": cfg["youtube_videos_per_query"],
            "order": "relevance", "regionCode": "IN", "relevanceLanguage": "en", "publishedAfter": after,
        })
        for it in data.get("items", []):
            vid = it.get("id", {}).get("videoId")
            if vid:
                videos[vid] = (it["snippet"].get("title", ""), it["snippet"].get("channelTitle", ""))
    log.info("youtube: %d candidate videos from %d queries", len(videos), len(cfg["youtube_queries"]))

    out: dict[str, dict] = {}
    for vid, (title, channel) in videos.items():
        page = None
        for _ in range(cfg["youtube_comment_pages"]):
            params = {"part": "snippet", "videoId": vid, "maxResults": 100, "order": "time", "textFormat": "plainText"}
            if page:
                params["pageToken"] = page
            try:
                data = _get("commentThreads", params)
            except YouTubeError as exc:
                if exc.reason in SKIP_REASONS:
                    break  # comments off / video gone: skip this video only
                raise
            for th in data.get("items", []):
                top = th["snippet"]["topLevelComment"]
                sn = top["snippet"]
                text = (sn.get("textDisplay") or "").strip()
                if not (cfg["reddit_min_chars"] <= len(text) <= 600) or "?" not in text:
                    continue
                if not relevant.search(f"{title} {text}"):
                    continue
                out[f"yt_{top['id']}"] = {
                    "reddit_id": f"yt_{top['id']}", "source": "youtube", "kind": "comment", "subreddit": channel,
                    "title": title, "text": text, "url": f"https://www.youtube.com/watch?v={vid}&lc={top['id']}",
                    "created_utc": _epoch(sn["publishedAt"]), "score": sn.get("likeCount", 0),
                    "num_comments": th["snippet"].get("totalReplyCount", 0),
                }
            page = data.get("nextPageToken")
            if not page:
                break
    return list(out.values())
