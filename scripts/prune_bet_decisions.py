"""Prune old rejected-decision rows from the append-only `bet_decisions` ledger.

Why: every recommendation generator writes a ledger row for every gate /
freshness refusal, every 15 minutes, for every candidate on every upcoming
match. Right after migration 028 that is roughly thousands of rows per tick
per sport and it grows without bound; the audit's disk-full history says an
unbounded writer on this VM is a real risk, not a theoretical one.

Policy (deliberately conservative):
  * `decision='bet'` rows are the money-path audit and are KEPT FOREVER by
    default (`--bet-retention-days 0`).
  * `decision='pass'` rows are kept 90 days. That still covers the API's
    maximum recent-count window (90 days), the 60-90 day CLV/market-gating
    readout, and every investigation window the monitor uses. The row is only
    a refusal record, not a settled wager. (Measured prod growth on
    2026-12-06: 88k rows in 2 days, 74k of them pass, so 180 days would retain
    ~8M rows; 90 days halves that.)
  * A run is a DRY RUN unless `--apply` is passed. Every batch is committed
    separately, so a timeout cannot hold a long lock or lose the counts.

Usage (inside the api container):
    python /app/scripts/prune_bet_decisions.py
    python /app/scripts/prune_bet_decisions.py --apply
    python /app/scripts/prune_bet_decisions.py --apply --pass-retention-days 90
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import psycopg2

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s - %(message)s")
logger = logging.getLogger("prune_bet_decisions")

MIN_PASS_RETENTION_DAYS = 30
MIN_BET_RETENTION_DAYS = 90
DEFAULT_PASS_RETENTION_DAYS = 90
DEFAULT_BATCH_SIZE = 5_000

_COUNT_SQL = """
    SELECT COUNT(*)
    FROM bet_decisions
    WHERE decision = %s
      AND evaluated_at < NOW() - (%s || ' days')::interval
"""

_DELETE_SQL = """
    DELETE FROM bet_decisions
    WHERE id IN (
        SELECT id
        FROM bet_decisions
        WHERE decision = %s
          AND evaluated_at < NOW() - (%s || ' days')::interval
        LIMIT %s
    )
"""


def prune_decision(cur, conn, decision: str, retention_days: int, batch_size: int, apply: bool) -> int:
    """Count (dry run) or delete (apply) rows of one decision older than the
    retention window. Returns the number of rows counted or deleted."""
    if retention_days <= 0:
        logger.info("%s rows: retention disabled (kept forever)", decision)
        return 0

    if not apply:
        cur.execute(_COUNT_SQL, (decision, retention_days))
        count = int(cur.fetchone()[0])
        logger.info(
            "DRY RUN: %s rows older than %d days: %d (pass --apply to delete)",
            decision,
            retention_days,
            count,
        )
        return count

    deleted = 0
    while True:
        cur.execute(_DELETE_SQL, (decision, retention_days, batch_size))
        batch = cur.rowcount or 0
        conn.commit()
        deleted += batch
        if batch:
            logger.info("%s rows: deleted %d (total %d)", decision, batch, deleted)
        if batch < batch_size:
            break
    logger.info("%s rows older than %d days deleted: %d", decision, retention_days, deleted)
    return deleted


def run(
    database_url: str,
    *,
    pass_retention_days: int = DEFAULT_PASS_RETENTION_DAYS,
    bet_retention_days: int = 0,
    batch_size: int = DEFAULT_BATCH_SIZE,
    apply: bool = False,
) -> dict[str, int]:
    if pass_retention_days and pass_retention_days < MIN_PASS_RETENTION_DAYS:
        raise ValueError(f"--pass-retention-days must be 0 or >= {MIN_PASS_RETENTION_DAYS}")
    if bet_retention_days and bet_retention_days < MIN_BET_RETENTION_DAYS:
        raise ValueError(f"--bet-retention-days must be 0 or >= {MIN_BET_RETENTION_DAYS}")
    if batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    counts: dict[str, int] = {}
    with psycopg2.connect(database_url) as conn:
        with conn.cursor() as cur:
            counts["pass"] = prune_decision(cur, conn, "pass", pass_retention_days, batch_size, apply)
            counts["bet"] = prune_decision(cur, conn, "bet", bet_retention_days, batch_size, apply)
    logger.info("done: %s", counts)
    return counts


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--pass-retention-days",
        type=int,
        default=DEFAULT_PASS_RETENTION_DAYS,
        help=f"Keep rejected decisions this many days (0 disables; min {MIN_PASS_RETENTION_DAYS}).",
    )
    p.add_argument(
        "--bet-retention-days",
        type=int,
        default=0,
        help=f"Keep accepted-bet decisions this many days (0 = forever; min {MIN_BET_RETENTION_DAYS}).",
    )
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Rows per committed DELETE batch.")
    p.add_argument("--apply", action="store_true", help="Actually delete; without this the run is a dry run.")
    p.add_argument("--database-url", default=os.environ.get("DATABASE_URL"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.database_url:
        logger.error("DATABASE_URL not set")
        return 2
    try:
        run(
            args.database_url,
            pass_retention_days=args.pass_retention_days,
            bet_retention_days=args.bet_retention_days,
            batch_size=args.batch_size,
            apply=args.apply,
        )
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
