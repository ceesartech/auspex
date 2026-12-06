"""Tests for the shared decision engine, `/api/v1/decisions/*` routes,
and accumulator correlation/stake-cap fixes.
"""

from __future__ import annotations

import sys
import uuid
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))


@pytest.fixture(autouse=True)
def mock_settings():
    with patch("config.settings") as mock:
        mock.JWT_SECRET = "test-secret-key-for-testing-only"
        mock.JWT_ALGORITHM = "HS256"
        mock.JWT_EXPIRATION_HOURS = 24
        mock.USER_DOB = "1994-05-09"
        mock.DATABASE_URL = "postgresql://test:test@localhost:5432/test_db"
        mock.REDIS_URL = "redis://localhost:6379/15"
        yield mock


class TestDecisionEngine:
    """Pure unit tests for services.decision_engine."""

    def test_accepts_clean_soccer_1x2_bet_within_all_caps(self):
        from services.decision_engine import BetCandidate, evaluate_bet

        cand = BetCandidate(
            sport="soccer",
            bet_type="1x2",
            selection="home",
            odds_decimal=2.20,
            model_prob=0.52,
            market_consensus_prob=0.47,
            odds_age_hours=1.5,
            match_id="m-1",
            bookmaker="pinnacle",
        )
        res = evaluate_bet(cand, bankroll=1000.0)

        assert res.decision == "bet"
        assert res.reject_reason is None
        assert res.expected_value == pytest.approx(0.52 * 2.20 - 1.0, abs=1e-5)
        assert res.edge_gap == pytest.approx(0.05, abs=1e-5)
        assert 0.0 < res.recommended_stake <= 25.0  # <= 2.5% hard ceiling
        assert len(res.policy_version) == 12
        assert all(c.passed for c in res.checks)

    def test_rejects_disabled_stream(self):
        from services.decision_engine import BetCandidate, evaluate_bet

        cand = BetCandidate(
            sport="mma",
            bet_type="moneyline",
            selection="fighter_a",
            odds_decimal=2.10,
            model_prob=0.60,
            market_consensus_prob=0.52,
            odds_age_hours=0.5,
        )
        res = evaluate_bet(cand, bankroll=1000.0)

        assert res.decision == "pass"
        assert res.reject_reason == "stream_disabled:mma:moneyline"
        assert res.recommended_stake == 0.0

    def test_rejects_stale_odds(self):
        from services.decision_engine import BetCandidate, evaluate_bet

        cand = BetCandidate(
            sport="soccer",
            bet_type="1x2",
            selection="home",
            odds_decimal=2.20,
            model_prob=0.52,
            market_consensus_prob=0.47,
            odds_age_hours=9.5,
        )
        res = evaluate_bet(cand, bankroll=1000.0)

        assert res.decision == "pass"
        assert res.reject_reason == "stale_odds"

    def test_rejects_an_unknown_odds_age_fail_closed(self):
        from services.decision_engine import BetCandidate, evaluate_bet

        cand = BetCandidate(
            sport="soccer",
            bet_type="1x2",
            selection="home",
            odds_decimal=2.20,
            model_prob=0.52,
            market_consensus_prob=0.47,
            odds_age_hours=None,
        )
        res = evaluate_bet(cand, bankroll=1000.0)

        assert res.decision == "pass"
        assert res.reject_reason == "stale_odds"

    def test_rejects_boundary_max_odds(self):
        from services.decision_engine import BetCandidate, evaluate_bet

        # Soccer 1x2 max_odds is 5.0 and boundary is strictly rejected (odds >= 5.0).
        cand = BetCandidate(
            sport="soccer",
            bet_type="1x2",
            selection="away",
            odds_decimal=5.0,
            model_prob=0.25,
            market_consensus_prob=0.20,
            odds_age_hours=1.0,
        )
        res = evaluate_bet(cand, bankroll=1000.0)

        assert res.decision == "pass"
        assert res.reject_reason == "odds_above_max"

    def test_rejects_missing_market_consensus_fail_closed(self):
        from services.decision_engine import BetCandidate, evaluate_bet

        cand = BetCandidate(
            sport="soccer",
            bet_type="1x2",
            selection="home",
            odds_decimal=2.10,
            model_prob=0.55,
            market_consensus_prob=None,
            odds_age_hours=1.0,
        )
        res = evaluate_bet(cand, bankroll=1000.0)

        assert res.decision == "pass"
        assert res.reject_reason == "no_market_consensus"

    def test_rejects_gap_above_max(self):
        from services.decision_engine import BetCandidate, evaluate_bet

        cand = BetCandidate(
            sport="soccer",
            bet_type="1x2",
            selection="home",
            odds_decimal=2.20,
            model_prob=0.58,
            market_consensus_prob=0.45,  # gap 0.13 > 0.10
            odds_age_hours=1.0,
        )
        res = evaluate_bet(cand, bankroll=1000.0)

        assert res.decision == "pass"
        assert res.reject_reason == "gap_above_max"

    def test_enforces_hard_max_stake_fraction_ceiling(self):
        from services.decision_engine import BetCandidate, evaluate_bet

        cand = BetCandidate(
            sport="soccer",
            bet_type="1x2",
            selection="home",
            odds_decimal=2.50,
            model_prob=0.55,
            market_consensus_prob=0.48,
            odds_age_hours=0.5,
        )
        # Even if caller asks for 20% cap, hard 2.5% rec_gating ceiling holds.
        res = evaluate_bet(cand, bankroll=1000.0, kelly_multiplier=1.0, max_stake_fraction=0.20)

        assert res.decision == "bet"
        assert res.recommended_stake == 25.0

    def test_portfolio_deduplicates_same_match_and_caps_exposure(self):
        from services.decision_engine import BetCandidate, evaluate_portfolio

        cands = [
            BetCandidate(
                sport="soccer",
                bet_type="1x2",
                selection="home",
                odds_decimal=2.20,
                model_prob=0.53,
                market_consensus_prob=0.47,
                odds_age_hours=1.0,
                match_id="match-A",
            ),
            BetCandidate(
                sport="soccer",
                bet_type="asian_handicap",
                selection="home_-0.5",
                odds_decimal=2.15,
                model_prob=0.52,
                market_consensus_prob=0.47,
                odds_age_hours=1.0,
                match_id="match-A",  # correlated duplicate match
            ),
            BetCandidate(
                sport="soccer",
                bet_type="1x2",
                selection="home",
                odds_decimal=2.30,
                model_prob=0.50,
                market_consensus_prob=0.44,
                odds_age_hours=1.0,
                match_id="match-B",
            ),
            BetCandidate(
                sport="soccer",
                bet_type="1x2",
                selection="home",
                odds_decimal=2.40,
                model_prob=0.48,
                market_consensus_prob=0.42,
                odds_age_hours=1.0,
                match_id="match-C",
            ),
        ]

        res = evaluate_portfolio(
            cands,
            bankroll=1000.0,
            max_daily_exposure_fraction=0.04,
            max_sport_exposure_fraction=0.04,
            allow_same_match=False,
            build_accumulator=True,
        )

        accepted_matches = [a.decision.match_id for a in res.accepted]
        assert len(accepted_matches) == len(set(accepted_matches))
        assert res.total_allocated_stake <= 40.0
        assert any(r.reject_reason == "duplicate_match_exposure" for r in res.rejected)
        assert res.accumulator_summary is not None
        assert res.accumulator_summary["unique_matches"] == res.accumulator_summary["leg_count"]
        assert res.accumulator_summary["recommended_stake"] <= 25.0

    def test_simulate_policy_compares_baseline_and_override_with_settled_roi(self):
        from services.decision_engine import BetCandidate, GateOverride, simulate_policy

        cands = [
            BetCandidate(
                sport="soccer",
                bet_type="1x2",
                selection="away",
                odds_decimal=5.5,  # rejected under baseline max_odds=5.0
                model_prob=0.23,
                market_consensus_prob=0.19,
                odds_age_hours=1.0,
                actual_outcome="won",
            ),
            BetCandidate(
                sport="soccer",
                bet_type="1x2",
                selection="home",
                odds_decimal=2.2,
                model_prob=0.52,
                market_consensus_prob=0.47,
                odds_age_hours=1.0,
                actual_outcome="lost",
            ),
        ]
        comp = simulate_policy(cands, bankroll=1000.0, override=GateOverride(max_odds=6.0))

        assert comp.baseline.accepted_count == 1
        assert comp.simulated.accepted_count == 2
        assert comp.newly_accepted == 1
        assert comp.newly_rejected == 0
        assert comp.baseline.reject_reason_counts == {"odds_above_max": 1}
        assert comp.simulated.settled_count == 2
        assert comp.simulated.settled_roi is not None

    def test_describe_gates_filters_by_sport(self):
        from services.decision_engine import describe_gates

        all_gates = describe_gates()
        soccer_gates = describe_gates(sport="soccer")

        assert len(all_gates["streams"]) > len(soccer_gates["streams"])
        assert all(s["sport"] == "soccer" for s in soccer_gates["streams"])
        assert soccer_gates["constants"]["max_stake_fraction"] == 0.025


class TestDecisionsRoutes:
    """Route handler tests for /api/v1/decisions/*."""

    @pytest.mark.asyncio
    async def test_get_gates_route_returns_policy_and_ledger_counts(self, mock_db, mock_row):
        from routes.decisions import get_gates

        mock_db.execute.return_value.fetchall.return_value = [
            mock_row(decision="bet", reason="accepted", cnt=12),
            mock_row(decision="pass", reason="gap_above_max", cnt=31),
        ]

        resp = await get_gates(
            sport="soccer",
            include_recent_counts=True,
            days=7,
            db=mock_db,
            user={"user_id": "owner"},
        )

        assert resp["policy_version"]
        assert len(resp["recent_ledger_summary"]) == 2
        assert resp["recent_ledger_summary"][0]["count"] == 12

    @pytest.mark.asyncio
    async def test_evaluate_route_uses_user_bankroll_and_records_when_requested(self, mock_db, mock_row):
        from routes.decisions import CandidatePayload, EvaluateRequest, evaluate_single_bet

        rec_id = uuid.uuid4()
        call_num = [0]

        def side_effect(query, params=None):
            call_num[0] += 1
            res = MagicMock()
            if call_num[0] == 1:
                res.fetchone.return_value = mock_row(preference_value={"value": 2000.0})
            else:
                res.fetchone.return_value = mock_row(id=rec_id)
            return res

        mock_db.execute.side_effect = side_effect

        req = EvaluateRequest(
            candidate=CandidatePayload(
                sport="soccer",
                bet_type="1x2",
                selection="home",
                odds_decimal=2.20,
                model_prob=0.52,
                market_consensus_prob=0.47,
                odds_age_hours=1.0,
            ),
            record=True,
        )
        resp = await evaluate_single_bet(req, db=mock_db, user={"user_id": "owner"})

        assert resp["decision"] == "bet"
        assert resp["bankroll"] == 2000.0
        assert resp["decision_id"] == str(rec_id)
        mock_db.commit.assert_called_once()

    @pytest.mark.asyncio
    async def test_simulate_route_is_read_only(self):
        from routes.decisions import CandidatePayload, GateOverridePayload, SimulateRequest, simulate_gate_policy

        req = SimulateRequest(
            candidates=[
                CandidatePayload(
                    sport="soccer",
                    bet_type="1x2",
                    selection="home",
                    odds_decimal=2.10,
                    model_prob=0.55,
                    market_consensus_prob=0.48,
                    odds_age_hours=1.0,
                )
            ],
            override=GateOverridePayload(min_ev=0.20),
        )
        resp = await simulate_gate_policy(req, user={"user_id": "owner"})

        assert resp["baseline"]["accepted_count"] == 1
        assert resp["simulated"]["accepted_count"] == 0
        assert resp["newly_rejected"] == 1

    @pytest.mark.asyncio
    async def test_ledger_route_returns_rows(self, mock_db, mock_row):
        from routes.decisions import list_decision_ledger

        row_id = uuid.uuid4()
        mock_db.execute.return_value.fetchall.return_value = [
            mock_row(
                id=row_id,
                evaluated_at=datetime(2026, 12, 3, 12, 0),
                source="batch_generator",
                sport="soccer",
                match_id=None,
                prediction_id=None,
                bet_type="1x2",
                selection="home",
                bookmaker="pinnacle",
                model_prob=0.52,
                market_consensus_prob=0.47,
                odds_decimal=2.20,
                odds_age_hours=1.2,
                expected_value=0.144,
                edge_gap=0.05,
                decision="bet",
                reject_reason=None,
                policy_version="abc123def456",
                kelly_fraction=0.025,
                recommended_stake=25.0,
                bankroll_snapshot=1000.0,
            )
        ]

        resp = await list_decision_ledger(
            sport="soccer",
            bet_type="1x2",
            decision="bet",
            reject_reason=None,
            limit=50,
            db=mock_db,
            user={"user_id": "owner"},
        )

        assert resp["count"] == 1
        assert resp["items"][0]["id"] == str(row_id)
        assert resp["items"][0]["decision"] == "bet"


class TestAccumulatorFixes:
    """Regression tests for RecommendationService.build_accumulator."""

    def test_build_accumulator_skips_same_match_and_caps_stake_at_max_fraction(self, mock_db, mock_row):
        from services.recommendation_service import RecommendationService

        shared_match = uuid.uuid4()
        other_match = uuid.uuid4()
        legs = [
            mock_row(
                recommendation_id=uuid.uuid4(),
                match_id=shared_match,
                sport="soccer",
                match_date=datetime(2026, 12, 10, 15, 0),
                league_name="Premier League",
                home_team="Arsenal",
                away_team="Chelsea",
                bet_type="1x2",
                selection="home",
                odds_at_recommendation=2.50,
                bookmaker="bet365",
                confidence_rating="high",
                expected_value=0.35,
                recommended_stake=25.0,
                reasoning="Leg 1",
                model_confidence=0.80,
            ),
            mock_row(
                recommendation_id=uuid.uuid4(),
                match_id=shared_match,  # duplicate match MUST be skipped
                sport="soccer",
                match_date=datetime(2026, 12, 10, 15, 0),
                league_name="Premier League",
                home_team="Arsenal",
                away_team="Chelsea",
                bet_type="asian_handicap",
                selection="home_-0.5",
                odds_at_recommendation=2.40,
                bookmaker="bet365",
                confidence_rating="high",
                expected_value=0.30,
                recommended_stake=25.0,
                reasoning="Correlated duplicate",
                model_confidence=0.79,
            ),
            mock_row(
                recommendation_id=uuid.uuid4(),
                match_id=other_match,
                sport="soccer",
                match_date=datetime(2026, 12, 10, 18, 0),
                league_name="La Liga",
                home_team="Barcelona",
                away_team="Sevilla",
                bet_type="1x2",
                selection="home",
                odds_at_recommendation=2.20,
                bookmaker="pinnacle",
                confidence_rating="high",
                expected_value=0.25,
                recommended_stake=25.0,
                reasoning="Leg 2",
                model_confidence=0.80,
            ),
        ]

        call_count = [0]

        def side_effect(query, params=None):
            call_count[0] += 1
            res = MagicMock()
            if call_count[0] == 1:
                res.fetchall.return_value = legs
            elif call_count[0] == 2:
                res.fetchone.return_value = mock_row(preference_value={"value": 1000.0})
            else:
                res.fetchone.return_value = None
            return res

        mock_db.execute.side_effect = side_effect

        svc = RecommendationService(mock_db)
        # The threshold now measures each selection's own p (0.54 / 0.57
        # here), not the joined headline max-class confidence (0.80).
        acc = svc.build_accumulator(min_legs=2, max_legs=5, confidence_threshold=0.50)

        assert len(acc.legs) == 2
        assert len({leg.match_info.match_id for leg in acc.legs}) == 2
        assert acc.recommended_stake <= 25.0  # hard 2.5% bankroll cap
