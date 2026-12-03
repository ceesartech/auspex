"""Unit tests for scripts/decision_ledger.py and migration 028."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "services" / "api" / "src"))

import decision_ledger  # noqa: E402
from services.decision_engine import compute_policy_version  # noqa: E402


def test_policy_version_matches_api_decision_engine():
    assert decision_ledger.policy_version() == compute_policy_version()
    assert len(decision_ledger.policy_version()) == 12


def test_record_decision_uses_savepoint_and_writes_row():
    cur = MagicMock()
    ok = decision_ledger.record_decision(
        cur,
        source="batch_generator",
        sport="soccer",
        bet_type="1x2",
        selection="home",
        decision="bet",
        odds_decimal=2.20,
        model_prob=0.52,
        market_consensus_prob=0.47,
        expected_value=0.144,
        kelly_fraction=0.025,
        recommended_stake=25.0,
        bankroll_snapshot=1000.0,
    )
    assert ok is True
    executed_sql = [call.args[0] for call in cur.execute.call_args_list]
    assert executed_sql[0] == "SAVEPOINT sp_bet_decisions"
    assert "INSERT INTO bet_decisions" in executed_sql[1]
    assert executed_sql[2] == "RELEASE SAVEPOINT sp_bet_decisions"


def test_record_decision_rolls_back_savepoint_on_missing_table():
    cur = MagicMock()

    def side_effect(sql, params=None):
        if "INSERT INTO bet_decisions" in sql:
            raise RuntimeError('relation "bet_decisions" does not exist')

    cur.execute.side_effect = side_effect

    ok = decision_ledger.record_decision(
        cur,
        source="batch_generator",
        sport="soccer",
        bet_type="1x2",
        selection="home",
        decision="pass",
        reject_reason="stale_odds",
    )
    assert ok is False
    executed_sql = [call.args[0] for call in cur.execute.call_args_list]
    assert "ROLLBACK TO SAVEPOINT sp_bet_decisions" in executed_sql


def test_record_decision_rejects_invalid_decision_value():
    cur = MagicMock()
    with pytest.raises(ValueError, match="decision must be"):
        decision_ledger.record_decision(
            cur,
            source="batch_generator",
            sport="soccer",
            bet_type="1x2",
            selection="home",
            decision="maybe",
        )


def test_migration_028_is_additive_and_idempotent():
    sql = (REPO_ROOT / "services/data-ingestion/db/migrations/028_bet_decisions_ledger.sql").read_text()
    assert "CREATE TABLE IF NOT EXISTS bet_decisions" in sql
    assert "CHECK (decision IN ('bet', 'pass'))" in sql
    assert "CREATE INDEX IF NOT EXISTS idx_bet_decisions_evaluated_at" in sql
    assert "policy_version" in sql
