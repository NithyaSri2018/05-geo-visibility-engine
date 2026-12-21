"""Pilgrim GEO/AEO visibility dashboard (Streamlit). Reads the SQLite file the weekly job commits."""
import os
import sqlite3
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DB = Path(os.environ.get("GEO_DB", ROOT / "data" / "geo.db"))

# Validated categorical slots 1-6 (light surface), fixed per brand so colour follows the entity.
BRAND_COLORS = {
    "Pilgrim": "#257de0",
    "Minimalist": "#f47230",
    "Mamaearth": "#00b894",
    "The Derma Co": "#f2a600",
    "Plum": "#ee7fac",
    "WOW Skin Science": "#008a17",
}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"

st.set_page_config(page_title="Pilgrim GEO visibility", page_icon="📈", layout="wide")


@st.cache_data(ttl=300)
def q(sql: str, params=()) -> pd.DataFrame:
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as c:
        return pd.read_sql_query(sql, c, params=params)


def lab(source, community) -> str:
    return f"YouTube: {community}" if source == "youtube" else f"r/{community}"


def themed(chart):
    return (
        chart.configure_axis(labelColor=INK2, titleColor=INK2, gridColor=GRID, domainColor="#c2c2c2", tickColor="#c2c2c2")
        .configure_legend(labelColor=INK2, titleColor=INK2, orient="bottom", direction="horizontal")
        .configure_view(strokeWidth=0)
    )


if not DB.exists():
    st.title("Pilgrim GEO / AEO visibility")
    st.info("No data yet. The weekly job has not produced `data/geo.db`.")
    st.stop()

sov = q("SELECT * FROM sov_summary ORDER BY run_date")
meta = q("SELECT * FROM meta").set_index("key")["value"].to_dict()

st.title("Pilgrim GEO / AEO visibility")
st.caption(f"Category: hair fall & hair growth · last successful run: **{meta.get('last_run', 'n/a')}**")

tab_sov, tab_q, tab_c, tab_m = st.tabs(["Share of voice", "What people ask", "Content to create", "Method"])

# ---------------------------------------------------------------- share of voice
with tab_sov:
    if sov.empty:
        st.info("No share-of-voice runs yet.")
    else:
        sov["share"] = sov["answers_mentioning"] / sov["total_questions"]
        models = sorted(sov["model"].unique())
        model = st.selectbox("Model", models) if len(models) > 1 else models[0]
        d = sov[sov["model"] == model]
        runs = sorted(d["run_date"].unique())
        latest = d[d["run_date"] == runs[-1]].set_index("brand")
        prev = d[d["run_date"] == runs[-2]].set_index("brand") if len(runs) > 1 else None

        c1, c2, c3 = st.columns(3)
        p = latest.loc["Pilgrim"]
        delta = f"{(p['share'] - prev.loc['Pilgrim']['share']) * 100:+.1f} pts vs {runs[-2]}" if prev is not None else None
        c1.metric("Pilgrim share of voice", f"{p['share']:.0%}", delta)
        c2.metric("Answers mentioning Pilgrim", f"{int(p['answers_mentioning'])} / {int(p['total_questions'])}")
        rank = int((latest["share"] > p["share"]).sum()) + 1
        c3.metric("Rank among 6 brands", f"#{rank}")
        st.caption(
            "Share of voice = % of the fixed buyer questions where the brand is named in a majority of repeated "
            f"AI answers ({model}). Run date of latest data: {runs[-1]}."
        )

        order = list(BRAND_COLORS)
        scale = alt.Scale(domain=order, range=[BRAND_COLORS[b] for b in order])
        st.subheader("Share of voice over time")
        if len(runs) < 2:
            st.info("Only one run so far, so the trend line appears after the next weekly run. Latest snapshot below.")
        line = (
            alt.Chart(d)
            .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=64, filled=True, stroke="white", strokeWidth=2))
            .encode(
                x=alt.X("run_date:T", title=None),
                y=alt.Y("share:Q", title="Questions where brand is mentioned", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("brand:N", scale=scale, title=None, legend=alt.Legend(symbolType="stroke")),
                tooltip=[alt.Tooltip("run_date:T", title="Run"), "brand:N",
                         alt.Tooltip("share:Q", format=".0%", title="Share"),
                         alt.Tooltip("answers_mentioning:Q", title="Questions mentioning"),
                         alt.Tooltip("total_questions:Q", title="Total questions")],
            )
            .properties(height=340)
        )
        st.altair_chart(themed(line), use_container_width=True)

        st.subheader("Latest run vs competitors")
        bar = (
            alt.Chart(latest.reset_index())
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=18)
            .encode(
                y=alt.Y("brand:N", sort="-x", title=None),
                x=alt.X("share:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("brand:N", scale=scale, legend=None),
                tooltip=["brand:N", alt.Tooltip("share:Q", format=".0%"), "answers_mentioning:Q", "total_questions:Q"],
            )
            .properties(height=230)
        )
        st.altair_chart(themed(bar), use_container_width=True)

        st.subheader("Which sources the AI cites")
        cites = q(
            """SELECT domain, COUNT(DISTINCT question_id || '-' || repeat_idx) AS answers_citing,
                      COUNT(DISTINCT question_id) AS questions
               FROM sov_citations WHERE run_date=? AND model=? GROUP BY domain ORDER BY answers_citing DESC LIMIT 15""",
            (runs[-1], model),
        )
        if cites.empty:
            st.info("No citations were returned for this run.")
        else:
            cb = (
                alt.Chart(cites)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=16, color="#257de0")
                .encode(
                    y=alt.Y("domain:N", sort="-x", title=None),
                    x=alt.X("answers_citing:Q", title="Answers citing this domain"),
                    tooltip=["domain:N", "answers_citing:Q", "questions:Q"],
                )
                .properties(height=max(200, 24 * len(cites)))
            )
            st.altair_chart(themed(cb), use_container_width=True)
            own = cites[cites["domain"].str.contains("discoverpilgrim", na=False)]
            st.caption("discoverpilgrim.com is cited in " + (f"{int(own['answers_citing'].iloc[0])} answers." if len(own) else "none of the answers this run."))

        with st.expander("Table view"):
            st.dataframe(d.drop(columns=["share"]).rename(columns={"answers_mentioning": "answers_mentioning"}), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- questions
with tab_q:
    rk = q("SELECT MAX(run_date) d FROM group_rankings")["d"].iloc[0]
    if rk is None:
        st.info("No ranked question groups yet.")
    else:
        rows = q(
            """SELECT r.rank, g.group_id, g.label AS question, r.mentions, r.latest_date FROM group_rankings r
               JOIN question_groups g ON g.group_id=r.group_id WHERE r.run_date=? ORDER BY r.rank LIMIT 30""",
            (rk,),
        )
        st.caption(f"Top question groups as of {rk}. Ranked by mentions, weighted so recent threads count more.")
        srcs = q("SELECT DISTINCT source, subreddit FROM signals ORDER BY 1, 2")
        srcs["label"] = [lab(a, b) for a, b in zip(srcs["source"], srcs["subreddit"])]
        sub = st.multiselect("Filter by community or channel", srcs["label"].tolist())
        for _, r in rows.iterrows():
            links = q(
                """SELECT s.url, s.source, s.subreddit, s.created_date, s.text FROM group_members m JOIN signals s ON s.reddit_id=m.reddit_id
                   WHERE m.group_id=? ORDER BY s.score DESC, s.created_utc DESC""",
                (int(r["group_id"]),),
            )
            links["label"] = [lab(a, b) for a, b in zip(links["source"], links["subreddit"])]
            if sub:
                links = links[links["label"].isin(sub)]
                if links.empty:
                    continue
            with st.expander(f"#{r['rank']}  {r['question']}  ·  {r['mentions']} mentions · latest {r['latest_date']}"):
                for _, l in links.head(8).iterrows():
                    st.markdown(f"- [{l['label']} · {l['created_date']}]({l['url']}): {l['text'][:160].strip()!r}")
        with st.expander("Table view"):
            st.dataframe(rows, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- content
with tab_c:
    picks = q(
        """SELECT p.run_date, p.rank, p.format, p.priority, p.pilgrim_gap, g.label, d.title, d.body
           FROM content_picks p JOIN question_groups g ON g.group_id=p.group_id
           LEFT JOIN content_drafts d ON d.group_id=p.group_id AND d.format=p.format
           WHERE p.run_date=(SELECT MAX(run_date) FROM content_picks) ORDER BY p.rank"""
    )
    if picks.empty:
        st.info("No content recommendations yet.")
    else:
        st.caption(
            f"Recommended for {picks['run_date'].iloc[0]}. Priority = recent demand on Reddit, boosted when "
            "the AI model does not mention Pilgrim for that question (a visibility gap)."
        )
        for _, r in picks.iterrows():
            gap = "Pilgrim not mentioned by the AI today" if r["pilgrim_gap"] else "Pilgrim already mentioned"
            with st.expander(f"#{r['rank']} · {r['format'].upper()} · {r['label']}   (priority {r['priority']:.2f} · {gap})", expanded=r["rank"] == 1):
                st.markdown(r["body"] if isinstance(r["body"], str) else "_Draft not available._")

# ---------------------------------------------------------------- method
with tab_m:
    st.markdown(
        """
**Questions.** Posts and comment questions are collected from Reddit and YouTube comments through their official APIs, rewritten to a
standalone question, embedded, and grouped by similarity. Groups keep stable ids across weeks; near-duplicates
are merged. Ranking = mentions with a 45-day half-life on recency.

**Share of voice.** A fixed, versioned set of 40 unbranded buyer questions is asked to Gemini (Google Search
grounding on, temperature 0) three times each. A brand counts for a question if it is named in the majority of
repeats. Cited source domains come from the grounding metadata.

**Limits.** One model (Gemini) is measured; other assistants may differ. Brand matching is by name aliases.
Weekly samples are small, so treat movements of a couple of questions as noise.
"""
    )
