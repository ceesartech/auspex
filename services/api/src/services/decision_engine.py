"""Shared deterministic betting decision engine backed by scripts/rec_gating.py.

Pure-function core used by both the FastAPI `/api/v1/decisions/*` endpoints
and batch/simulation callers. Never touches Postgres or Redis directly so
every decision, portfolio allocation, and what-if policy simulation is 100%
deterministic and unit-testable in milliseconds.

Single source of truth invariant: all stream enable/disable flags, odds/EV/gap
caps, MAX_STAKE_FRACTION, MAX_ODDS_AGE_HOURS, and MIN_CONSENSUS_BOOKS come
directly from `scripts/rec_gating.py`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[4] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import rec_gating  # noqa: E402

DEFAULT_MIN_EV: float = 0.05
DEFAULT_KELLY_MULTIPLIER: float = 0.25
DEFAULT_DAILY_EXPOSURE_FRACTION: float = 0.10
DEFAULT_MATCH_EXPOSURE_FRACTION: float = 0.025
DEFAULT_SPORT_EXPOSURE_FRACTION: float = 0.05


@dataclass(frozen=True)
class GateCheckDetail:
    """One deterministic gate or sizing rule evaluated on a candidate bet."""

    rule: str
    passed: bool
    reason: Optional[str] = None
    observed: Optional[float] = None
    threshold: Optional[float] = None


@dataclass(frozen=True)
class GateOverride:
    """Optional what-if override applied during policy simulation."""

    enabled: Optional[bool] = None
    max_odds: Optional[float] = None
    max_ev: Optional[float] = None
    max_gap: Optional[float] = None
    min_ev: Optional[float] = None
    max_odds_age_hours: Optional[float] = None
    max_stake_fraction: Optional[float] = None
    kelly_multiplier: Optional[float] = None


@dataclass(frozen=True)
class BetCandidate:
    """Input representation of one candidate wager to evaluate."""

    sport: str
    bet_type: str
    selection: str
    odds_decimal: float
    model_prob: float
    market_consensus_prob: Optional[float] = None
    odds_age_hours: Optional[float] = None
    match_id: Optional[str] = None
    prediction_id: Optional[str] = None
    bookmaker: Optional[str] = None
    expected_value: Optional[float] = None
    actual_outcome: Optional[str] = None  # optional 'won' | 'lost' | 'push' for replay


@dataclass(frozen=True)
class BetDecisionResult:
    """Deterministic decision, sizing, and full audit trace for one candidate."""

    decision: str  # "bet" | "pass"
    reject_reason: Optional[str]
    sport: str
    bet_type: str
    selection: str
    match_id: Optional[str]
    prediction_id: Optional[str]
    bookmaker: Optional[str]
    odds_decimal: float
    model_prob: float
    market_consensus_prob: Optional[float]
    odds_age_hours: Optional[float]
    expected_value: float
    edge_gap: Optional[float]
    full_kelly_fraction: float
    applied_kelly_fraction: float
    recommended_stake: float
    bankroll: float
    policy_version: str
    gate_snapshot: Dict[str, Any]
    checks: List[GateCheckDetail] = field(default_factory=list)


@dataclass(frozen=True)
class PortfolioAllocation:
    """One accepted bet after portfolio exposure caps are enforced."""

    decision: BetDecisionResult
    allocated_stake: float
    capped_by: Optional[str] = None


@dataclass(frozen=True)
class PortfolioDecisionResult:
    """Complete portfolio evaluation across a slate of candidate bets."""

    policy_version: str
    bankroll: float
    accepted: List[PortfolioAllocation]
    rejected: List[BetDecisionResult]
    total_allocated_stake: float
    total_exposure_fraction: float
    total_expected_profit: float
    exposure_by_sport: Dict[str, float]
    exposure_by_match: Dict[str, float]
    accumulator_summary: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class SimulationSummary:
    """Aggregate stats for one policy arm in a what-if simulation."""

    accepted_count: int
    rejected_count: int
    total_stake: float
    total_expected_profit: float
    mean_ev: float
    reject_reason_counts: Dict[str, int]
    settled_count: int = 0
    settled_pnl: float = 0.0
    settled_roi: Optional[float] = None


@dataclass(frozen=True)
class SimulationComparison:
    """Side-by-side comparison of baseline rec_gating vs candidate overrides."""

    policy_version: str
    baseline: SimulationSummary
    simulated: SimulationSummary
    newly_accepted: int
    newly_rejected: int
    stake_delta: float
    expected_profit_delta: float


def compute_policy_version() -> str:
    """Deterministic short SHA-256 hash of the active rec_gating policy table."""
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


def gate_for(sport: str, bet_type: str) -> rec_gating.MarketGate:
    """Public re-export of the rec_gating policy lookup for serving-layer
    callers (the recommendations service uses it to keep stale pending recs
    from disabled streams out of an accumulator)."""
    return rec_gating.gate_for(sport, bet_type)


def _effective_gate(
    sport: str,
    bet_type: str,
    override: Optional[GateOverride] = None,
) -> rec_gating.MarketGate:
    base = rec_gating.gate_for(sport, bet_type)
    if override is None:
        return base
    return rec_gating.MarketGate(
        enabled=base.enabled if override.enabled is None else override.enabled,
        max_odds=base.max_odds if override.max_odds is None else override.max_odds,
        max_ev=base.max_ev if override.max_ev is None else override.max_ev,
        max_gap=base.max_gap if override.max_gap is None else override.max_gap,
        note=base.note,
    )


def compute_ev(model_prob: float, odds_decimal: float) -> float:
    """Expected value per 1 unit staked: p * odds - 1."""
    return float(model_prob) * float(odds_decimal) - 1.0


def compute_kelly_fraction(model_prob: float, odds_decimal: float) -> float:
    """Full Kelly fraction for decimal odds, floored at 0."""
    if odds_decimal <= 1.0:
        return 0.0
    ev = compute_ev(model_prob, odds_decimal)
    if ev <= 0.0:
        return 0.0
    return ev / (float(odds_decimal) - 1.0)


def evaluate_bet(
    candidate: BetCandidate,
    *,
    bankroll: float = 1000.0,
    min_ev: float = DEFAULT_MIN_EV,
    kelly_multiplier: float = DEFAULT_KELLY_MULTIPLIER,
    max_stake_fraction: float = rec_gating.MAX_STAKE_FRACTION,
    override: Optional[GateOverride] = None,
) -> BetDecisionResult:
    """Evaluate a single candidate bet against rec_gating + freshness + Kelly caps."""
    sport = (candidate.sport or "").strip().lower()
    bet_type = (candidate.bet_type or "").strip().lower()
    gate = _effective_gate(sport, bet_type, override)
    policy_ver = compute_policy_version()

    eff_min_ev = min_ev if (override is None or override.min_ev is None) else override.min_ev
    eff_max_age = (
        rec_gating.MAX_ODDS_AGE_HOURS
        if (override is None or override.max_odds_age_hours is None)
        else override.max_odds_age_hours
    )
    eff_kelly_mult = (
        kelly_multiplier if (override is None or override.kelly_multiplier is None) else override.kelly_multiplier
    )
    # Never exceed the hard rec_gating.MAX_STAKE_FRACTION unless an explicit
    # simulation override sets max_stake_fraction.
    if override is not None and override.max_stake_fraction is not None:
        eff_max_stake_frac = override.max_stake_fraction
    else:
        eff_max_stake_frac = min(float(max_stake_fraction), rec_gating.MAX_STAKE_FRACTION)

    ev = (
        float(candidate.expected_value)
        if candidate.expected_value is not None
        else compute_ev(candidate.model_prob, candidate.odds_decimal)
    )
    edge_gap = (
        float(candidate.model_prob) - float(candidate.market_consensus_prob)
        if candidate.market_consensus_prob is not None
        else None
    )

    checks: List[GateCheckDetail] = []
    first_reject: Optional[str] = None

    def _record(
        rule: str,
        passed: bool,
        reason: Optional[str] = None,
        observed: Optional[float] = None,
        threshold: Optional[float] = None,
    ) -> None:
        nonlocal first_reject
        checks.append(
            GateCheckDetail(
                rule=rule,
                passed=passed,
                reason=None if passed else reason,
                observed=observed,
                threshold=threshold,
            )
        )
        if not passed and first_reject is None:
            first_reject = reason

    # 1. Stream enablement (matches rec_gating.passes_gate order)
    _record(
        "stream_enabled",
        gate.enabled,
        f"stream_disabled:{sport}:{bet_type}",
    )

    # 2. Odds freshness. Unknown age is a REJECT, matching the batch
    # generators' is_stale_odds(None) == True: "we cannot measure it" is not
    # "it is fresh". The generators always supply the age; an API caller that
    # has just seen the price can pass 0.
    if candidate.odds_age_hours is None:
        _record("odds_freshness", False, "stale_odds", observed=None, threshold=eff_max_age)
    else:
        fresh = float(candidate.odds_age_hours) <= eff_max_age
        _record(
            "odds_freshness",
            fresh,
            "stale_odds",
            observed=round(float(candidate.odds_age_hours), 4),
            threshold=eff_max_age,
        )

    # 3. Odds validity + max_odds ceiling (strictly < max_odds, matching rec_gating)
    valid_odds = float(candidate.odds_decimal) > 1.0
    _record(
        "valid_odds",
        valid_odds,
        "invalid_odds",
        observed=float(candidate.odds_decimal),
        threshold=1.0,
    )
    if gate.max_odds is not None:
        _record(
            "max_odds",
            float(candidate.odds_decimal) < gate.max_odds,
            "odds_above_max",
            observed=float(candidate.odds_decimal),
            threshold=gate.max_odds,
        )

    # 4. Minimum and maximum EV bounds
    _record(
        "min_ev",
        ev >= eff_min_ev,
        "ev_below_min",
        observed=round(ev, 6),
        threshold=eff_min_ev,
    )
    if gate.max_ev is not None:
        _record(
            "max_ev",
            ev <= gate.max_ev,
            "ev_above_max",
            observed=round(ev, 6),
            threshold=gate.max_ev,
        )

    # 5. Model-vs-market consensus gap cap (fail closed when consensus missing)
    if gate.max_gap is not None:
        if edge_gap is None:
            _record("max_gap", False, "no_market_consensus", observed=None, threshold=gate.max_gap)
        else:
            _record(
                "max_gap",
                edge_gap <= gate.max_gap,
                "gap_above_max",
                observed=round(edge_gap, 6),
                threshold=gate.max_gap,
            )

    full_kelly = compute_kelly_fraction(candidate.model_prob, candidate.odds_decimal)
    applied_kelly = min(full_kelly * eff_kelly_mult, eff_max_stake_frac)
    if first_reject is None and applied_kelly <= 0.0:
        _record("positive_kelly", False, "non_positive_kelly", observed=applied_kelly, threshold=0.0)
    else:
        _record("positive_kelly", applied_kelly > 0.0, "non_positive_kelly", observed=round(applied_kelly, 6))

    accepted = first_reject is None
    recommended_stake = round(max(0.0, float(bankroll) * applied_kelly), 2) if accepted else 0.0

    gate_snapshot = {
        "enabled": gate.enabled,
        "max_odds": gate.max_odds,
        "max_ev": gate.max_ev,
        "max_gap": gate.max_gap,
        "min_ev": eff_min_ev,
        "max_odds_age_hours": eff_max_age,
        "max_stake_fraction": eff_max_stake_frac,
        "kelly_multiplier": eff_kelly_mult,
        "note": gate.note,
    }

    return BetDecisionResult(
        decision="bet" if accepted else "pass",
        reject_reason=first_reject,
        sport=sport,
        bet_type=bet_type,
        selection=candidate.selection,
        match_id=candidate.match_id,
        prediction_id=candidate.prediction_id,
        bookmaker=candidate.bookmaker,
        odds_decimal=round(float(candidate.odds_decimal), 4),
        model_prob=round(float(candidate.model_prob), 6),
        market_consensus_prob=(
            round(float(candidate.market_consensus_prob), 6) if candidate.market_consensus_prob is not None else None
        ),
        odds_age_hours=round(float(candidate.odds_age_hours), 4) if candidate.odds_age_hours is not None else None,
        expected_value=round(ev, 6),
        edge_gap=round(edge_gap, 6) if edge_gap is not None else None,
        full_kelly_fraction=round(full_kelly, 6),
        applied_kelly_fraction=round(applied_kelly if accepted else 0.0, 6),
        recommended_stake=recommended_stake,
        bankroll=round(float(bankroll), 2),
        policy_version=policy_ver,
        gate_snapshot=gate_snapshot,
        checks=checks,
    )


def evaluate_portfolio(
    candidates: Sequence[BetCandidate],
    *,
    bankroll: float = 1000.0,
    min_ev: float = DEFAULT_MIN_EV,
    kelly_multiplier: float = DEFAULT_KELLY_MULTIPLIER,
    max_stake_fraction: float = rec_gating.MAX_STAKE_FRACTION,
    max_daily_exposure_fraction: float = DEFAULT_DAILY_EXPOSURE_FRACTION,
    max_match_exposure_fraction: float = DEFAULT_MATCH_EXPOSURE_FRACTION,
    max_sport_exposure_fraction: float = DEFAULT_SPORT_EXPOSURE_FRACTION,
    allow_same_match: bool = False,
    build_accumulator: bool = False,
    max_accumulator_legs: int = 5,
    override: Optional[GateOverride] = None,
) -> PortfolioDecisionResult:
    """Evaluate a slate of candidates with correlation and exposure limits."""
    policy_ver = compute_policy_version()
    evaluated = [
        evaluate_bet(
            c,
            bankroll=bankroll,
            min_ev=min_ev,
            kelly_multiplier=kelly_multiplier,
            max_stake_fraction=max_stake_fraction,
            override=override,
        )
        for c in candidates
    ]

    # Rank passing candidates by EV descending so highest-value picks claim exposure first.
    passing = sorted(
        [r for r in evaluated if r.decision == "bet"],
        key=lambda r: (r.expected_value, r.model_prob),
        reverse=True,
    )
    rejected = [r for r in evaluated if r.decision != "bet"]

    daily_budget = max(0.0, float(bankroll) * max_daily_exposure_fraction)
    match_budget = max(0.0, float(bankroll) * max_match_exposure_fraction)
    sport_budget = max(0.0, float(bankroll) * max_sport_exposure_fraction)

    daily_used = 0.0
    by_sport: Dict[str, float] = {}
    by_match: Dict[str, float] = {}
    seen_matches: set[str] = set()
    accepted: List[PortfolioAllocation] = []

    for res in passing:
        match_key = res.match_id
        if not allow_same_match and match_key and match_key in seen_matches:
            rejected.append(_reject_portfolio(res, "duplicate_match_exposure"))
            continue

        remaining_daily = max(0.0, daily_budget - daily_used)
        remaining_sport = max(0.0, sport_budget - by_sport.get(res.sport, 0.0))
        remaining_match = max(0.0, match_budget - by_match.get(match_key, 0.0)) if match_key else match_budget

        allowed = min(res.recommended_stake, remaining_daily, remaining_sport, remaining_match)
        capped_by: Optional[str] = None
        if allowed < res.recommended_stake:
            if remaining_daily <= remaining_sport and remaining_daily <= remaining_match:
                capped_by = "daily_exposure_cap"
            elif remaining_sport <= remaining_match:
                capped_by = "sport_exposure_cap"
            else:
                capped_by = "match_exposure_cap"

        allocated = round(allowed, 2)
        if allocated <= 0.0:
            rejected.append(_reject_portfolio(res, capped_by or "exposure_cap_exhausted"))
            continue

        daily_used = round(daily_used + allocated, 2)
        by_sport[res.sport] = round(by_sport.get(res.sport, 0.0) + allocated, 2)
        if match_key:
            by_match[match_key] = round(by_match.get(match_key, 0.0) + allocated, 2)
            seen_matches.add(match_key)

        accepted.append(PortfolioAllocation(decision=res, allocated_stake=allocated, capped_by=capped_by))

    total_ev_profit = round(sum(a.allocated_stake * a.decision.expected_value for a in accepted), 2)
    exposure_frac = round(daily_used / float(bankroll), 6) if bankroll > 0 else 0.0

    acc_summary: Optional[Dict[str, Any]] = None
    if build_accumulator and len(accepted) >= 2:
        legs = accepted[:max_accumulator_legs]
        total_odds = 1.0
        combined_prob = 1.0
        for leg in legs:
            total_odds *= leg.decision.odds_decimal
            combined_prob *= leg.decision.model_prob
        acc_ev = compute_ev(combined_prob, total_odds)
        acc_kelly = min(
            compute_kelly_fraction(combined_prob, total_odds) * kelly_multiplier,
            min(max_stake_fraction, rec_gating.MAX_STAKE_FRACTION),
        )
        acc_stake = round(float(bankroll) * acc_kelly, 2)
        acc_summary = {
            "leg_count": len(legs),
            "unique_matches": len({leg.decision.match_id for leg in legs if leg.decision.match_id}),
            "total_odds": round(total_odds, 4),
            "combined_probability": round(combined_prob, 6),
            "expected_value": round(acc_ev, 6),
            "recommended_stake": acc_stake,
            "potential_return": round(acc_stake * total_odds, 2),
        }

    return PortfolioDecisionResult(
        policy_version=policy_ver,
        bankroll=round(float(bankroll), 2),
        accepted=accepted,
        rejected=rejected,
        total_allocated_stake=daily_used,
        total_exposure_fraction=exposure_frac,
        total_expected_profit=total_ev_profit,
        exposure_by_sport=by_sport,
        exposure_by_match=by_match,
        accumulator_summary=acc_summary,
    )


def _reject_portfolio(res: BetDecisionResult, reason: str) -> BetDecisionResult:
    checks = list(res.checks) + [GateCheckDetail(rule="portfolio_exposure", passed=False, reason=reason)]
    return BetDecisionResult(
        decision="pass",
        reject_reason=reason,
        sport=res.sport,
        bet_type=res.bet_type,
        selection=res.selection,
        match_id=res.match_id,
        prediction_id=res.prediction_id,
        bookmaker=res.bookmaker,
        odds_decimal=res.odds_decimal,
        model_prob=res.model_prob,
        market_consensus_prob=res.market_consensus_prob,
        odds_age_hours=res.odds_age_hours,
        expected_value=res.expected_value,
        edge_gap=res.edge_gap,
        full_kelly_fraction=res.full_kelly_fraction,
        applied_kelly_fraction=0.0,
        recommended_stake=0.0,
        bankroll=res.bankroll,
        policy_version=res.policy_version,
        gate_snapshot=res.gate_snapshot,
        checks=checks,
    )


def _summarize_simulation(
    candidates: Sequence[BetCandidate],
    results: Sequence[BetDecisionResult],
) -> SimulationSummary:
    accepted = [(c, r) for c, r in zip(candidates, results) if r.decision == "bet"]
    rejected = [r for r in results if r.decision != "bet"]
    reason_counts: Dict[str, int] = {}
    for r in rejected:
        key = r.reject_reason or "unknown"
        reason_counts[key] = reason_counts.get(key, 0) + 1

    total_stake = round(sum(r.recommended_stake for _, r in accepted), 2)
    total_ev_profit = round(sum(r.recommended_stake * r.expected_value for _, r in accepted), 2)
    mean_ev = round(sum(r.expected_value for _, r in accepted) / len(accepted), 6) if accepted else 0.0

    settled_count = 0
    settled_stake = 0.0
    settled_pnl = 0.0
    for cand, res in accepted:
        outcome = (cand.actual_outcome or "").strip().lower()
        if outcome not in ("won", "lost", "push"):
            continue
        settled_count += 1
        settled_stake += res.recommended_stake
        if outcome == "won":
            settled_pnl += res.recommended_stake * (res.odds_decimal - 1.0)
        elif outcome == "lost":
            settled_pnl -= res.recommended_stake

    settled_roi = round(settled_pnl / settled_stake, 6) if settled_stake > 0 else None
    return SimulationSummary(
        accepted_count=len(accepted),
        rejected_count=len(rejected),
        total_stake=total_stake,
        total_expected_profit=total_ev_profit,
        mean_ev=mean_ev,
        reject_reason_counts=reason_counts,
        settled_count=settled_count,
        settled_pnl=round(settled_pnl, 2),
        settled_roi=settled_roi,
    )


def simulate_policy(
    candidates: Sequence[BetCandidate],
    *,
    bankroll: float = 1000.0,
    min_ev: float = DEFAULT_MIN_EV,
    kelly_multiplier: float = DEFAULT_KELLY_MULTIPLIER,
    max_stake_fraction: float = rec_gating.MAX_STAKE_FRACTION,
    override: Optional[GateOverride] = None,
) -> SimulationComparison:
    """Compare baseline rec_gating policy vs what-if overrides on a candidate set."""
    baseline_results = [
        evaluate_bet(
            c,
            bankroll=bankroll,
            min_ev=min_ev,
            kelly_multiplier=kelly_multiplier,
            max_stake_fraction=max_stake_fraction,
            override=None,
        )
        for c in candidates
    ]
    simulated_results = [
        evaluate_bet(
            c,
            bankroll=bankroll,
            min_ev=min_ev,
            kelly_multiplier=kelly_multiplier,
            max_stake_fraction=max_stake_fraction,
            override=override,
        )
        for c in candidates
    ]

    newly_accepted = sum(
        1 for b, s in zip(baseline_results, simulated_results) if b.decision != "bet" and s.decision == "bet"
    )
    newly_rejected = sum(
        1 for b, s in zip(baseline_results, simulated_results) if b.decision == "bet" and s.decision != "bet"
    )
    base_summary = _summarize_simulation(candidates, baseline_results)
    sim_summary = _summarize_simulation(candidates, simulated_results)

    return SimulationComparison(
        policy_version=compute_policy_version(),
        baseline=base_summary,
        simulated=sim_summary,
        newly_accepted=newly_accepted,
        newly_rejected=newly_rejected,
        stake_delta=round(sim_summary.total_stake - base_summary.total_stake, 2),
        expected_profit_delta=round(sim_summary.total_expected_profit - base_summary.total_expected_profit, 2),
    )


def describe_gates(sport: Optional[str] = None) -> Dict[str, Any]:
    """Return full structured introspection of rec_gating policy constants and streams."""
    norm_sport = sport.strip().lower() if sport else None
    streams = []
    for (s, bet_type), gate in sorted(rec_gating.GATES.items()):
        if norm_sport and s != norm_sport:
            continue
        streams.append(
            {
                "sport": s,
                "bet_type": bet_type,
                "enabled": gate.enabled,
                "max_odds": gate.max_odds,
                "max_ev": gate.max_ev,
                "max_gap": gate.max_gap,
                "note": gate.note,
            }
        )

    defaults = []
    for s, gate in sorted(rec_gating.SPORT_DEFAULTS.items()):
        if norm_sport and s != norm_sport:
            continue
        defaults.append(
            {
                "sport": s,
                "enabled": gate.enabled,
                "max_odds": gate.max_odds,
                "max_ev": gate.max_ev,
                "max_gap": gate.max_gap,
                "note": gate.note,
            }
        )

    return {
        "policy_version": compute_policy_version(),
        "constants": {
            "max_stake_fraction": rec_gating.MAX_STAKE_FRACTION,
            "max_odds_age_hours": rec_gating.MAX_ODDS_AGE_HOURS,
            "min_consensus_books": rec_gating.MIN_CONSENSUS_BOOKS,
            "default_min_ev": DEFAULT_MIN_EV,
            "default_kelly_multiplier": DEFAULT_KELLY_MULTIPLIER,
        },
        "streams": streams,
        "sport_defaults": defaults,
    }


def decision_to_dict(result: BetDecisionResult) -> Dict[str, Any]:
    """Serialize BetDecisionResult cleanly for JSON responses or DB logging."""
    return asdict(result)
