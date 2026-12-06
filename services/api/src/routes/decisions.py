"""Decision Engine API endpoints: gate introspection, bet evaluation, portfolio sizing,
policy simulation, and immutable bet_decisions ledger queries.

All endpoints read live gating rules directly from `scripts/rec_gating.py` via
`services/decision_engine.py`, eliminating policy drift between batch generators
and the serving API.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from auth.dependencies import require_auth
from database import get_db
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from services.decision_engine import (
    DEFAULT_DAILY_EXPOSURE_FRACTION,
    DEFAULT_KELLY_MULTIPLIER,
    DEFAULT_MATCH_EXPOSURE_FRACTION,
    DEFAULT_MIN_EV,
    DEFAULT_SPORT_EXPOSURE_FRACTION,
    BetCandidate,
    BetDecisionResult,
    GateOverride,
    describe_gates,
    evaluate_bet,
    evaluate_portfolio,
    simulate_policy,
)
from sqlalchemy import text
from sqlalchemy.orm import Session

router = APIRouter()
logger = logging.getLogger(__name__)


class CandidatePayload(BaseModel):
    """One candidate wager submitted for evaluation, portfolio sizing, or simulation."""

    sport: str = Field(..., min_length=1, max_length=32)
    bet_type: str = Field(..., min_length=1, max_length=64)
    selection: str = Field(..., min_length=1, max_length=128)
    odds_decimal: float = Field(..., gt=1.0)
    model_prob: float = Field(..., ge=0.0, le=1.0)
    market_consensus_prob: Optional[float] = Field(None, ge=0.0, le=1.0)
    odds_age_hours: Optional[float] = Field(None, ge=0.0)
    match_id: Optional[str] = None
    prediction_id: Optional[str] = None
    bookmaker: Optional[str] = Field(None, max_length=64)
    expected_value: Optional[float] = None
    actual_outcome: Optional[str] = Field(None, pattern="^(won|lost|push)$")

    def to_candidate(self) -> BetCandidate:
        return BetCandidate(
            sport=self.sport,
            bet_type=self.bet_type,
            selection=self.selection,
            odds_decimal=self.odds_decimal,
            model_prob=self.model_prob,
            market_consensus_prob=self.market_consensus_prob,
            odds_age_hours=self.odds_age_hours,
            match_id=self.match_id,
            prediction_id=self.prediction_id,
            bookmaker=self.bookmaker,
            expected_value=self.expected_value,
            actual_outcome=self.actual_outcome,
        )


class GateOverridePayload(BaseModel):
    """Optional what-if policy overrides for `/api/v1/decisions/simulate`."""

    enabled: Optional[bool] = None
    max_odds: Optional[float] = Field(None, gt=1.0)
    max_ev: Optional[float] = Field(None, ge=0.0)
    max_gap: Optional[float] = Field(None, ge=0.0, le=1.0)
    min_ev: Optional[float] = Field(None, ge=0.0)
    max_odds_age_hours: Optional[float] = Field(None, gt=0.0)
    max_stake_fraction: Optional[float] = Field(None, gt=0.0, le=0.25)
    kelly_multiplier: Optional[float] = Field(None, gt=0.0, le=1.0)

    def to_override(self) -> GateOverride:
        return GateOverride(
            enabled=self.enabled,
            max_odds=self.max_odds,
            max_ev=self.max_ev,
            max_gap=self.max_gap,
            min_ev=self.min_ev,
            max_odds_age_hours=self.max_odds_age_hours,
            max_stake_fraction=self.max_stake_fraction,
            kelly_multiplier=self.kelly_multiplier,
        )


class EvaluateRequest(BaseModel):
    candidate: CandidatePayload
    bankroll: Optional[float] = Field(None, gt=0.0)
    min_ev: float = Field(DEFAULT_MIN_EV, ge=0.0)
    kelly_multiplier: float = Field(DEFAULT_KELLY_MULTIPLIER, gt=0.0, le=1.0)
    max_stake_fraction: float = Field(0.025, gt=0.0, le=0.25)
    record: bool = Field(False, description="Append immutable audit row to bet_decisions when true")


class PortfolioRequest(BaseModel):
    candidates: List[CandidatePayload] = Field(..., min_length=1, max_length=500)
    bankroll: Optional[float] = Field(None, gt=0.0)
    min_ev: float = Field(DEFAULT_MIN_EV, ge=0.0)
    kelly_multiplier: float = Field(DEFAULT_KELLY_MULTIPLIER, gt=0.0, le=1.0)
    max_stake_fraction: float = Field(0.025, gt=0.0, le=0.25)
    max_daily_exposure_fraction: float = Field(DEFAULT_DAILY_EXPOSURE_FRACTION, gt=0.0, le=1.0)
    max_match_exposure_fraction: float = Field(DEFAULT_MATCH_EXPOSURE_FRACTION, gt=0.0, le=0.25)
    max_sport_exposure_fraction: float = Field(DEFAULT_SPORT_EXPOSURE_FRACTION, gt=0.0, le=0.5)
    allow_same_match: bool = False
    build_accumulator: bool = False
    max_accumulator_legs: int = Field(5, ge=2, le=10)
    record: bool = False


class SimulateRequest(BaseModel):
    candidates: List[CandidatePayload] = Field(..., min_length=1, max_length=2000)
    bankroll: float = Field(1000.0, gt=0.0)
    min_ev: float = Field(DEFAULT_MIN_EV, ge=0.0)
    kelly_multiplier: float = Field(DEFAULT_KELLY_MULTIPLIER, gt=0.0, le=1.0)
    max_stake_fraction: float = Field(0.025, gt=0.0, le=0.25)
    override: GateOverridePayload = Field(default_factory=GateOverridePayload)


def _resolve_bankroll(db: Session, requested: Optional[float]) -> float:
    if requested is not None:
        return float(requested)
    try:
        row = db.execute(
            text("SELECT preference_value FROM user_preferences WHERE preference_key = 'bankroll'")
        ).fetchone()
        if row and row.preference_value is not None:
            val = row.preference_value
            if isinstance(val, dict):
                return float(val.get("value", 1000.0))
            return float(val)
    except Exception as exc:
        logger.warning("Could not read user bankroll preference; using 1000.0 default: %s", exc)
    return 1000.0


def _persist_decision(
    db: Session,
    result: BetDecisionResult,
    source: str,
    user_id: str,
    *,
    strict: bool = False,
) -> Optional[str]:
    """Append one immutable row to bet_decisions.

    Returns the inserted UUID, or None when the insert is skipped. `strict`
    re-raises instead: an endpoint that was asked to record the decision must
    not answer 200 with a null id when nothing was recorded (the audit row is
    the whole point of record=true).
    """
    try:
        row = db.execute(
            text(
                """
                INSERT INTO bet_decisions (
                    source, sport, match_id, prediction_id, bet_type, selection,
                    bookmaker, model_prob, market_consensus_prob, odds_decimal,
                    odds_age_hours, expected_value, edge_gap, decision,
                    reject_reason, policy_version, kelly_fraction, recommended_stake,
                    bankroll_snapshot, gate_snapshot, context
                ) VALUES (
                    :source, :sport, :match_id, :prediction_id, :bet_type, :selection,
                    :bookmaker, :model_prob, :market_consensus_prob, :odds_decimal,
                    :odds_age_hours, :expected_value, :edge_gap, :decision,
                    :reject_reason, :policy_version, :kelly_fraction, :recommended_stake,
                    :bankroll_snapshot, CAST(:gate_snapshot AS jsonb), CAST(:context AS jsonb)
                )
                RETURNING id
                """
            ),
            {
                "source": source,
                "sport": result.sport,
                "match_id": result.match_id,
                "prediction_id": result.prediction_id,
                "bet_type": result.bet_type,
                "selection": result.selection,
                "bookmaker": result.bookmaker,
                "model_prob": result.model_prob,
                "market_consensus_prob": result.market_consensus_prob,
                "odds_decimal": result.odds_decimal,
                "odds_age_hours": result.odds_age_hours,
                "expected_value": result.expected_value,
                "edge_gap": result.edge_gap,
                "decision": result.decision,
                "reject_reason": result.reject_reason,
                "policy_version": result.policy_version,
                "kelly_fraction": result.applied_kelly_fraction,
                "recommended_stake": result.recommended_stake,
                "bankroll_snapshot": result.bankroll,
                "gate_snapshot": json.dumps(result.gate_snapshot),
                "context": json.dumps({"user_id": user_id, "checks": [asdict(c) for c in result.checks]}),
            },
        ).fetchone()
        db.commit()
        return str(row.id) if row else None
    except Exception as exc:
        logger.error("Failed to persist bet_decisions audit row (source=%s): %s", source, exc)
        try:
            db.rollback()
        except Exception:
            pass
        if strict:
            raise
        return None


@router.get("/gates")
async def get_gates(
    sport: Optional[str] = Query(None),
    include_recent_counts: bool = Query(True),
    days: int = Query(7, ge=1, le=90),
    db: Session = Depends(get_db),
    user: dict = Depends(require_auth),
) -> Dict[str, Any]:
    """Inspect active rec_gating policy, caps, policy_version, and recent ledger counts."""
    payload = describe_gates(sport=sport)
    if include_recent_counts:
        try:
            rows = db.execute(
                text(
                    """
                    SELECT decision, COALESCE(reject_reason, 'accepted') AS reason, COUNT(*) AS cnt
                    FROM bet_decisions
                    WHERE evaluated_at >= NOW() - (:days * INTERVAL '1 day')
                      AND (:sport IS NULL OR sport = :sport)
                    GROUP BY decision, COALESCE(reject_reason, 'accepted')
                    ORDER BY cnt DESC
                    """
                ),
                {"days": days, "sport": sport.strip().lower() if sport else None},
            ).fetchall()
            payload["recent_ledger_summary"] = [
                {"decision": r.decision, "reason": r.reason, "count": int(r.cnt)} for r in rows
            ]
        except Exception as exc:
            logger.warning("Skipping bet_decisions recent summary (migration 028 pending?): %s", exc)
            payload["recent_ledger_summary"] = []
    return payload


@router.post("/evaluate")
async def evaluate_single_bet(
    request: EvaluateRequest,
    db: Session = Depends(get_db),
    user: dict = Depends(require_auth),
) -> Dict[str, Any]:
    """Evaluate one candidate bet against canonical rec_gating + Kelly rules."""
    bankroll = _resolve_bankroll(db, request.bankroll)
    result = evaluate_bet(
        request.candidate.to_candidate(),
        bankroll=bankroll,
        min_ev=request.min_ev,
        kelly_multiplier=request.kelly_multiplier,
        max_stake_fraction=request.max_stake_fraction,
    )
    decision_id = None
    if request.record:
        try:
            decision_id = _persist_decision(
                db, result, "api_evaluate", str(user.get("user_id", "unknown")), strict=True
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to persist the decision audit row; nothing was recorded",
            ) from exc
    response = asdict(result)
    response["decision_id"] = decision_id
    return response


@router.post("/portfolio")
async def evaluate_bet_portfolio(
    request: PortfolioRequest,
    db: Session = Depends(get_db),
    user: dict = Depends(require_auth),
) -> Dict[str, Any]:
    """Evaluate and size a slate of bets with correlation and exposure caps."""
    bankroll = _resolve_bankroll(db, request.bankroll)
    result = evaluate_portfolio(
        [c.to_candidate() for c in request.candidates],
        bankroll=bankroll,
        min_ev=request.min_ev,
        kelly_multiplier=request.kelly_multiplier,
        max_stake_fraction=request.max_stake_fraction,
        max_daily_exposure_fraction=request.max_daily_exposure_fraction,
        max_match_exposure_fraction=request.max_match_exposure_fraction,
        max_sport_exposure_fraction=request.max_sport_exposure_fraction,
        allow_same_match=request.allow_same_match,
        build_accumulator=request.build_accumulator,
        max_accumulator_legs=request.max_accumulator_legs,
    )
    recorded_ids: List[str] = []
    if request.record:
        uid = str(user.get("user_id", "unknown"))
        failed = 0
        for decision in [a.decision for a in result.accepted] + result.rejected:
            try:
                did = _persist_decision(db, decision, "api_portfolio", uid, strict=True)
            except Exception:
                failed += 1
                continue
            if did:
                recorded_ids.append(did)
        if failed:
            # Report the partial write instead of returning 200 as if the
            # whole slate were durably audited.
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=(f"Failed to persist {failed} decision audit row(s); " f"{len(recorded_ids)} were recorded"),
            )
    response = asdict(result)
    response["recorded_decision_ids"] = recorded_ids
    return response


@router.post("/simulate")
async def simulate_gate_policy(
    request: SimulateRequest,
    user: dict = Depends(require_auth),
) -> Dict[str, Any]:
    """Pure read-only what-if simulation comparing baseline rec_gating vs overrides."""
    comparison = simulate_policy(
        [c.to_candidate() for c in request.candidates],
        bankroll=request.bankroll,
        min_ev=request.min_ev,
        kelly_multiplier=request.kelly_multiplier,
        max_stake_fraction=request.max_stake_fraction,
        override=request.override.to_override(),
    )
    return asdict(comparison)


@router.get("/ledger")
async def list_decision_ledger(
    sport: Optional[str] = Query(None),
    bet_type: Optional[str] = Query(None),
    decision: Optional[str] = Query(None, pattern="^(bet|pass)$"),
    reject_reason: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=1000),
    db: Session = Depends(get_db),
    user: dict = Depends(require_auth),
) -> Dict[str, Any]:
    """Query recent immutable bet_decisions audit records."""
    rows = db.execute(
        text(
            """
            SELECT id, evaluated_at, source, sport, match_id, prediction_id,
                   bet_type, selection, bookmaker, model_prob, market_consensus_prob,
                   odds_decimal, odds_age_hours, expected_value, edge_gap,
                   decision, reject_reason, policy_version, kelly_fraction,
                   recommended_stake, bankroll_snapshot
            FROM bet_decisions
            WHERE (:sport IS NULL OR sport = :sport)
              AND (:bet_type IS NULL OR bet_type = :bet_type)
              AND (:decision IS NULL OR decision = :decision)
              AND (:reject_reason IS NULL OR reject_reason = :reject_reason)
            ORDER BY evaluated_at DESC
            LIMIT :limit
            """
        ),
        {
            "sport": sport.strip().lower() if sport else None,
            "bet_type": bet_type.strip().lower() if bet_type else None,
            "decision": decision,
            "reject_reason": reject_reason,
            "limit": limit,
        },
    ).fetchall()

    items = [
        {
            "id": str(r.id),
            "evaluated_at": r.evaluated_at.isoformat() if r.evaluated_at else None,
            "source": r.source,
            "sport": r.sport,
            "match_id": str(r.match_id) if r.match_id else None,
            "prediction_id": str(r.prediction_id) if r.prediction_id else None,
            "bet_type": r.bet_type,
            "selection": r.selection,
            "bookmaker": r.bookmaker,
            "model_prob": r.model_prob,
            "market_consensus_prob": r.market_consensus_prob,
            "odds_decimal": r.odds_decimal,
            "odds_age_hours": r.odds_age_hours,
            "expected_value": r.expected_value,
            "edge_gap": r.edge_gap,
            "decision": r.decision,
            "reject_reason": r.reject_reason,
            "policy_version": r.policy_version,
            "kelly_fraction": r.kelly_fraction,
            "recommended_stake": r.recommended_stake,
            "bankroll_snapshot": r.bankroll_snapshot,
        }
        for r in rows
    ]
    return {"count": len(items), "items": items}
