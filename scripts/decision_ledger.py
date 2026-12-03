"""Batch-script helper for appending immutable decision rows to `bet_decisions`.

Used by `scripts/generate_recommendations*.py` so both accepted (`bet`) and
rejected (`pass`) evaluations are preserved durably even when pending rows in
`betting_recommendations` are deleted and refreshed every 15 minutes.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

import rec_gating

logger = logging.getLogger(__name__)


def policy_version() -> str:
    """Deterministic fingerprint of the current rec_gating policy table."""
    canonical = {
        "max_stake_fraction": rec_gating.MAX_STAKE_FRACTION,
        "max_odds_age_hours": rec_gating.MAX_ODDS_AGE_HOURS,
        "min_consensus_books": rec_gating.MIN_CONSENSUS_BOOKS,
        "gates": {
            f"{sport}:{bet_type}": {
                "enabled": g.enabled,
                "max_odds": g.max_odds,
                "max_ev": g.max_ev,
                "max_gap": g.max_gap,
            }
            for (sport, bet_type), g in sorted(rec_gating.GATES.items())
        },
        "sport_defaults": {
            sport: {
                "enabled": g.enabled,
                "max_odds": g.max_odds,
                "max_ev": g.max_ev,
                "max_gap": g.max_gap,
            }
            for sport, g in sorted(rec_gating.SPORT_DEFAULTS.items())
        },
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


_INSERT_SQL = """
    INSERT INTO bet_decisions (
        source, sport, match_id, prediction_id, bet_type, selection,
        bookmaker, model_prob, market_consensus_prob, odds_decimal,
        odds_age_hours, expected_value, edge_gap, decision,
        reject_reason, policy_version, kelly_fraction, recommended_stake,
        bankroll_snapshot, gate_snapshot, context
    ) VALUES (
        %(source)s, %(sport)s, %(match_id)s, %(prediction_id)s, %(bet_type)s, %(selection)s,
        %(bookmaker)s, %(model_prob)s, %(market_consensus_prob)s, %(odds_decimal)s,
        %(odds_age_hours)s, %(expected_value)s, %(edge_gap)s, %(decision)s,
        %(reject_reason)s, %(policy_version)s, %(kelly_fraction)s, %(recommended_stake)s,
        %(bankroll_snapshot)s, %(gate_snapshot)s::jsonb, %(context)s::jsonb
    )
"""


def record_decision(
    cur,
    *,
    source: str,
    sport: str,
    bet_type: str,
    selection: str,
    decision: str,
    match_id: str | None = None,
    prediction_id: str | None = None,
    bookmaker: str | None = None,
    model_prob: float | None = None,
    market_consensus_prob: float | None = None,
    odds_decimal: float | None = None,
    odds_age_hours: float | None = None,
    expected_value: float | None = None,
    reject_reason: str | None = None,
    kelly_fraction: float = 0.0,
    recommended_stake: float = 0.0,
    bankroll_snapshot: float | None = None,
    context: dict[str, Any] | None = None,
) -> bool:
    """Append one audit row to `bet_decisions` inside the caller's DB cursor.

    Uses a SAVEPOINT so if migration 028 has not yet been applied in a given
    environment, the caller's outer transaction is never poisoned and a loud
    warning is logged instead of failing silently.
    """
    if decision not in ("bet", "pass"):
        raise ValueError(f"decision must be 'bet' or 'pass', got {decision!r}")

    gate = rec_gating.gate_for(sport, bet_type)
    edge_gap = (
        float(model_prob) - float(market_consensus_prob)
        if (model_prob is not None and market_consensus_prob is not None)
        else None
    )
    gate_snapshot = {
        "enabled": gate.enabled,
        "max_odds": gate.max_odds,
        "max_ev": gate.max_ev,
        "max_gap": gate.max_gap,
        "max_stake_fraction": rec_gating.MAX_STAKE_FRACTION,
        "max_odds_age_hours": rec_gating.MAX_ODDS_AGE_HOURS,
    }
    params = {
        "source": source,
        "sport": (sport or "").strip().lower(),
        "match_id": match_id,
        "prediction_id": prediction_id,
        "bet_type": (bet_type or "").strip().lower(),
        "selection": selection,
        "bookmaker": bookmaker,
        "model_prob": model_prob,
        "market_consensus_prob": market_consensus_prob,
        "odds_decimal": odds_decimal,
        "odds_age_hours": odds_age_hours,
        "expected_value": expected_value,
        "edge_gap": edge_gap,
        "decision": decision,
        "reject_reason": reject_reason,
        "policy_version": policy_version(),
        "kelly_fraction": float(kelly_fraction),
        "recommended_stake": float(recommended_stake),
        "bankroll_snapshot": bankroll_snapshot,
        "gate_snapshot": json.dumps(gate_snapshot),
        "context": json.dumps(context or {}),
    }

    try:
        cur.execute("SAVEPOINT sp_bet_decisions")
        cur.execute(_INSERT_SQL, params)
        cur.execute("RELEASE SAVEPOINT sp_bet_decisions")
        return True
    except Exception as exc:
        logger.warning("bet_decisions ledger insert skipped (%s/%s): %s", sport, bet_type, exc)
        try:
            cur.execute("ROLLBACK TO SAVEPOINT sp_bet_decisions")
        except Exception:
            pass
        return False
