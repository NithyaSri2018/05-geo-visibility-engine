"""Weekly orchestrator.  python -m geo.run_weekly [--mock] [--run-date YYYY-MM-DD] [--stages a,b,c]"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date

STAGES = ["ingest", "cluster", "rank", "sov", "content", "export"]
ALIASES = {"reddit": "ingest", "youtube": "ingest"}  # older stage names


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="offline synthetic data, sandboxed DB/output (demo/tests only)")
    ap.add_argument("--run-date", default=date.today().isoformat())
    ap.add_argument("--stages", default=",".join(STAGES), help=f"comma list from: {', '.join(STAGES)}")
    ap.add_argument("--reset", choices=["groups", "questions"],
                    help="one-off: delete derived groups/rankings/drafts (and with 'questions' also the Gemini rewrite + embeddings) "
                         "so they are rebuilt; raw signals and share-of-voice history are kept")
    ap.add_argument("--mock-batch", type=int, default=0, help="mock mode: which synthetic batch of posts to serve (0 or 1)")
    args = ap.parse_args(argv)
    if args.mock:
        os.environ["GEO_MOCK"] = "1"
    os.environ["GEO_MOCK_BATCH"] = str(args.mock_batch)

    from . import cluster, config, content, db, export, ingest, rank, sov
    from .llm import LLM

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("geo")
    wanted = [ALIASES.get(s.strip(), s.strip()) for s in args.stages.split(",") if s.strip()]
    bad = set(wanted) - set(STAGES)
    if bad:
        ap.error(f"unknown stages: {bad}")

    conn, llm = db.connect(), LLM()
    log.info("run_date=%s db=%s mock=%s stages=%s", args.run_date, config.DB_PATH, config.MOCK, wanted)
    if args.reset:
        cluster.reset_derived(conn, args.reset)
    failures = []
    for stage in STAGES:
        if stage not in wanted:
            continue
        try:
            if stage == "ingest":
                res = ingest.run(conn, args.run_date)
            elif stage == "cluster":
                res = cluster.run(conn, llm)
            elif stage == "rank":
                res = {"ranked": rank.compute_ranking(conn, args.run_date)}
            elif stage == "sov":
                res = sov.run(conn, llm, args.run_date)
            elif stage == "content":
                res = content.run(conn, llm, args.run_date)
            else:
                res = export.export_all(conn, args.run_date)
            log.info("stage %-8s ok: %s", stage, res)
        except Exception:
            # One failing stage must not block independent ones (e.g. Reddit down, SoV still runs), but the job fails.
            log.exception("stage %s FAILED", stage)
            failures.append(stage)
    if not failures:
        db.set_meta(conn, "last_run", f"{args.run_date} {db.now_iso()}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
