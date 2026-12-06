#!/usr/bin/env python3
"""Seed synthetic historical lottery draws for local dev / demo.

The general seed_dev_data.py is out of sync with the current schema, so this is
a standalone, schema-correct seeder for the `lottery_draws` table. It generates
uniformly-random draws for Powerball and Mega Millions across the most recent
scheduled draw dates, so the analysis / recommendation / backtest features have
data to work against.

The draws are uniformly random — which is exactly how real lottery draws behave.
This seed deliberately encodes NO pattern to "discover"; the engine's value is in
statistical-profile fitting and jackpot-share (EV) avoidance, not prediction.

Usage:
    python scripts/seed_lottery_draws.py --draws 200
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import random
import sys
from datetime import date, timedelta

import psycopg2
from psycopg2.extras import execute_values


def _load_rules():
    """Load lottery_rules by file path (same shim as the fetch scripts: the
    repo-root `services/` namespace package shadows the api package)."""
    if "lottery_rules" in sys.modules:
        return sys.modules["lottery_rules"]
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in (
        "/app/services/api/src/services/lottery_rules.py",
        os.path.join(here, "..", "services", "api", "src", "services", "lottery_rules.py"),
    ):
        if os.path.isfile(candidate):
            spec = importlib.util.spec_from_file_location("lottery_rules", candidate)
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            sys.modules["lottery_rules"] = mod
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("lottery_rules.py not found (container or repo checkout expected)")


_RULES = _load_rules()
# Derive the matrices from the era-aware registry. The old hardcoded
# mega_millions bonus_max=25 was the pre-Apr-2025 pool and seeded draws the
# real feed would reject.
GAMES = {
    game: {
        "main_count": _RULES.current_rules(game).main_count,
        "main_max": _RULES.current_rules(game).main_max,
        "bonus_max": _RULES.current_rules(game).bonus_max,
        "weekdays": set(_RULES.DRAW_WEEKDAYS[game]),
    }
    for game in ("powerball", "mega_millions")
}


def recent_draw_dates(weekdays: set, n: int, today: date) -> list:
    """The `n` most recent scheduled draw dates on/before `today`."""
    dates = []
    d = today
    while len(dates) < n:
        if d.weekday() in weekdays:
            dates.append(d)
        d -= timedelta(days=1)
    return dates


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--draws", type=int, default=200, help="Number of draws to seed per game (default 200).")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for reproducible synthetic draws.")
    p.add_argument("--database-url", default=os.environ.get("DATABASE_URL"))
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.database_url:
        print("DATABASE_URL not set")
        return 2

    rng = random.Random(args.seed)
    today = date.today()
    total = 0
    with psycopg2.connect(args.database_url) as conn:
        with conn.cursor() as cur:
            for game, cfg in GAMES.items():
                rows = []
                for dt in recent_draw_dates(cfg["weekdays"], args.draws, today):
                    numbers = sorted(rng.sample(range(1, cfg["main_max"] + 1), cfg["main_count"]))
                    bonus = rng.randint(1, cfg["bonus_max"])
                    jackpot = rng.choice([20, 40, 75, 120, 300, 500]) * 1_000_000
                    rows.append((game, dt, numbers, bonus, jackpot))
                execute_values(
                    cur,
                    """
                    INSERT INTO lottery_draws (game, draw_date, numbers, bonus_number, jackpot_amount)
                    VALUES %s
                    ON CONFLICT (game, draw_date) DO NOTHING
                    """,
                    rows,
                )
                total += len(rows)
                print(f"  {game}: prepared {len(rows)} draws")
        conn.commit()
    print(f"Done. Inserted up to {total} draws (existing dates skipped).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
