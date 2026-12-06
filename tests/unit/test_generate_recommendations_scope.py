"""Scope guards for the soccer recommendation generator.

The 2026-09 cross-sport incident class: a generator that scans every sport,
or deletes by match without a bet_type filter, can withdraw another
generator's live picks. These pin the soccer list/delete scoping and the
"all matches failed" exit code (a green DAG over a broken generator was the
July constant-prior incident's failure mode).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]


def _load():
    name = "generate_recommendations_scope_under_test"
    if name in sys.modules:
        return sys.modules[name]
    path = REPO / "scripts" / "generate_recommendations.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gr = _load()


class RecordingCursor:
    def __init__(self, rows=None):
        self.rows = rows or []
        self.sql: list[str] = []
        self.params: list = []

    def execute(self, sql, params=None):
        self.sql.append(" ".join(str(sql).split()))
        self.params.append(params)

    def fetchall(self):
        return self.rows


class DictRow(dict):
    __getattr__ = dict.__getitem__


def test_list_upcoming_is_scoped_to_soccer_leagues():
    cur = RecordingCursor(
        [
            DictRow(match_id="m1", eligible=True),
            DictRow(match_id="m2", eligible=False),
        ]
    )
    eligible = gr.list_upcoming(cur, days=7, min_team_history=10)
    assert eligible == ["m1"]
    sql = cur.sql[0]
    assert "JOIN leagues l ON l.id = m.league_id" in sql
    assert "l.sport = 'soccer'" in sql


def test_delete_pending_is_scoped_to_the_generator_bet_types():
    cur = RecordingCursor()
    gr.delete_pending(cur, "match-1")
    sql = cur.sql[0]
    assert "bet_type = ANY(%s)" in sql
    assert cur.params[0][0] == "match-1"
    assert tuple(cur.params[0][1]) == tuple(gr.ODDS_TO_PREDICTION)


def test_all_matches_failing_exits_non_zero():
    with patch.object(
        gr,
        "run",
        return_value={"recommendations": 0, "matches": 0, "evaluated": 3, "suppressed": 0, "failures": 3},
    ):
        assert gr.main(["--database-url", "postgresql://example/db"]) == 1


def test_a_minority_of_match_failures_does_not_fail_the_task():
    with patch.object(
        gr,
        "run",
        return_value={"recommendations": 4, "matches": 2, "evaluated": 10, "suppressed": 0, "failures": 1},
    ):
        assert gr.main(["--database-url", "postgresql://example/db"]) == 0
