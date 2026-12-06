"""Unit tests for lottery_backtest.run_generate — one tracked line per
(game, strategy, target draw), lines logged visibly. Fake DB, no network."""

from __future__ import annotations

import importlib.util
import sys
from datetime import date, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bt = _load("lottery_backtest", REPO / "scripts" / "lottery_backtest.py")

# 40 plausible historical draws so generation has stats to work with. The
# draw_date is what the era filter and the bonus-window split read.
FAKE_DRAWS = [
    {
        "numbers": [3 + i % 5, 11 + i % 7, 23 + i % 9, 40 + i % 11, 55 + i % 13],
        "bonus_number": 1 + i % 20,
        "draw_date": date(2025, 6, 1) + timedelta(days=i),
    }
    for i in range(40)
]


class FakeCursor:
    """Routes queries by shape: draw loads, dedup lookups, inserts."""

    def __init__(self, existing_line: dict | None):
        self.existing_line = existing_line
        self.inserts: list = []
        self.draw_params: list = []
        self._last = None

    def execute(self, sql, params=None):
        self._last = " ".join(sql.split())
        if self._last.startswith("INSERT INTO lottery_predictions"):
            self.inserts.append(params)
        elif "FROM lottery_draws" in self._last:
            self.draw_params.append(params)

    def fetchall(self):
        assert "FROM lottery_draws" in self._last
        return FAKE_DRAWS

    def fetchone(self):
        assert "FROM lottery_predictions" in self._last
        return self.existing_line

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeConn:
    def __init__(self, existing_line):
        self.cur = FakeCursor(existing_line)
        self.committed = False

    def cursor(self, cursor_factory=None):
        return self.cur

    def commit(self):
        self.committed = True


def test_fresh_target_inserts_one_line_per_game_strategy():
    conn = FakeConn(existing_line=None)
    written = bt.run_generate(conn, today=date(2026, 8, 5), seed=7)
    n_expected = len(bt.GAME_CONFIG) * len(bt.STRATEGIES)
    assert written == n_expected
    assert len(conn.cur.inserts) == n_expected
    assert conn.committed


def test_already_tracked_target_inserts_nothing():
    existing = {"numbers": [4, 18, 26, 43, 51], "bonus_number": 4}
    conn = FakeConn(existing_line=existing)
    written = bt.run_generate(conn, today=date(2026, 8, 5), seed=7)
    assert written == 0
    assert conn.cur.inserts == []
    assert conn.committed  # still commits (a no-op transaction)


def test_same_day_draw_is_a_valid_target():
    """Monday 2026-08-03 is a Powerball draw night; it must not be skipped
    just because the daily run starts that morning (the old +1-day scan did
    exactly that, so half of every week's draws never got a tracked line)."""
    conn = FakeConn(existing_line=None)
    bt.run_generate(conn, today=date(2026, 8, 3), seed=7)
    # INSERT params are positional: (game, strategy, numbers, bonus,
    # score, features, rationale, target).
    targets = {params[7] for params in conn.cur.inserts}
    assert date(2026, 8, 3) in targets  # Powerball Monday
    assert date(2026, 8, 4) in targets  # Mega Millions Tuesday


def test_load_draws_applies_the_current_era_window():
    """The batch ledger must read the same era-filtered history as the API:
    MM mains from 2017-10-31, MM bonuses only from the 2025-04-08 pool."""
    cur = FakeCursor(existing_line=None)
    main, bonus = bt.load_draws(cur, "mega_millions")
    assert len(main) == len(FAKE_DRAWS)
    assert len(bonus) == len(FAKE_DRAWS)  # every fixture draw is in the bonus era
    game, main_start, limit = cur.draw_params[0]
    assert (game, main_start, limit) == ("mega_millions", date(2017, 10, 31), 200)
