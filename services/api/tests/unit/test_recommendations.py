"""Tests for recommendation service and endpoints"""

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


class TestRecommendationService:
    """Test RecommendationService"""

    def test_get_active_recommendations(self, mock_db, mock_row, mock_settings):
        from services.recommendation_service import RecommendationService

        rows = [
            mock_row(
                recommendation_id=uuid.uuid4(),
                match_id=uuid.uuid4(),
                sport="soccer",
                match_date=datetime(2025, 3, 15, 15, 0),
                league_name="Premier League",
                home_team="Arsenal",
                away_team="Chelsea",
                bet_type="1x2",
                selection="home",
                odds_at_recommendation=1.85,
                bookmaker="bet365",
                confidence_rating="high",
                expected_value=0.12,
                recommended_stake=25.0,
                reasoning="Strong home form",
                status="pending",
                model_name="ensemble",
                model_confidence=0.72,
            ),
        ]

        # get_active_recommendations now also queries race_recommendations
        # (horse racing merged into the unified feed). Return the team rows
        # for the betting query and nothing for the horse-racing query so
        # this test stays focused on the team-sport path.
        def _exec(query, params=None):
            result = MagicMock()
            result.fetchall.return_value = [] if "race_recommendations" in str(query) else rows
            return result

        mock_db.execute.side_effect = _exec

        service = RecommendationService(mock_db)
        recs = service.get_active_recommendations(limit=10)

        assert len(recs) == 1
        assert recs[0].market_type == "1x2"
        assert recs[0].outcome == "home"
        assert recs[0].recommended_odds == 1.85
        assert recs[0].confidence_level == "high"
        # The match id must be the MATCH, not the recommendation id.
        assert recs[0].match_info.match_id == str(rows[0].match_id)
        assert recs[0].sport == "soccer"
        # p = (EV + 1) / odds, not the joined headline confidence (0.72).
        assert recs[0].model_probability == pytest.approx(1.12 / 1.85)

    def test_get_active_recommendations_empty(self, mock_db, mock_settings):
        from services.recommendation_service import RecommendationService

        mock_db.execute.return_value.fetchall.return_value = []

        service = RecommendationService(mock_db)
        recs = service.get_active_recommendations()

        assert recs == []

    def test_get_active_recommendations_with_filters(self, mock_db, mock_settings):
        from services.recommendation_service import RecommendationService

        mock_db.execute.return_value.fetchall.return_value = []

        service = RecommendationService(mock_db)
        service.get_active_recommendations(
            confidence_level="HIGH",
            market_type="1x2",
            min_odds=1.5,
            max_odds=3.0,
        )

        # Verify query was executed with params
        mock_db.execute.assert_called_once()
        call_args = mock_db.execute.call_args
        params = call_args[0][1] if len(call_args[0]) > 1 else call_args[1]
        # SQL uses UPPER(confidence_rating); the bound value must be uppercased.
        assert params["confidence_level"] == "HIGH"
        assert params["market_type"] == "1x2"

    def test_get_high_value_recommendations(self, mock_db, mock_row, mock_settings):
        from services.recommendation_service import RecommendationService

        rows = [
            mock_row(
                recommendation_id=uuid.uuid4(),
                match_id=uuid.uuid4(),
                sport="soccer",
                match_date=datetime(2025, 3, 15, 15, 0),
                league_name="La Liga",
                home_team="Barcelona",
                away_team="Real Madrid",
                bet_type="over_under",
                selection="over_2.5",
                odds_at_recommendation=1.95,
                bookmaker="betmgm",
                confidence_rating="very_high",
                expected_value=0.18,
                recommended_stake=50.0,
                reasoning="Both teams score a lot",
                model_confidence=0.75,
            ),
        ]

        # As with get_active, the high-value path now also merges
        # horse-racing recs — return [] for that query.
        def _exec(query, params=None):
            result = MagicMock()
            result.fetchall.return_value = [] if "race_recommendations" in str(query) else rows
            return result

        mock_db.execute.side_effect = _exec

        service = RecommendationService(mock_db)
        recs = service.get_high_value_recommendations(min_ev=0.10)

        assert len(recs) == 1
        assert recs[0].expected_value == 0.18
        assert recs[0].match_info.match_id == str(rows[0].match_id)
        assert recs[0].model_probability == pytest.approx(1.18 / 1.95)

    def test_build_accumulator_not_enough_legs(self, mock_db, mock_settings):
        from services.recommendation_service import RecommendationService

        mock_db.execute.return_value.fetchall.return_value = []

        service = RecommendationService(mock_db)

        with pytest.raises(ValueError, match="Not enough qualifying"):
            service.build_accumulator(min_legs=3)

    def test_build_accumulator_success(self, mock_db, mock_row, mock_settings):
        from services.recommendation_service import RecommendationService

        legs = [
            mock_row(
                recommendation_id=uuid.uuid4(),
                match_id=uuid.uuid4(),
                sport="soccer",
                match_date=datetime(2025, 3, 15, 15, 0),
                league_name="Premier League",
                home_team="Arsenal",
                away_team="Chelsea",
                bet_type="1x2",
                selection="home",
                odds_at_recommendation=1.85,
                bookmaker="bet365",
                confidence_rating="high",
                expected_value=0.12,
                recommended_stake=25.0,
                reasoning="Strong form",
                model_confidence=0.72,
            ),
            mock_row(
                recommendation_id=uuid.uuid4(),
                match_id=uuid.uuid4(),
                sport="soccer",
                match_date=datetime(2025, 3, 15, 17, 30),
                league_name="La Liga",
                home_team="Barcelona",
                away_team="Sevilla",
                bet_type="btts",
                selection="yes",
                odds_at_recommendation=1.65,
                bookmaker="betmgm",
                confidence_rating="high",
                expected_value=0.08,
                recommended_stake=20.0,
                reasoning="High-scoring teams",
                model_confidence=0.75,
            ),
        ]

        # First call returns legs, second returns bankroll
        call_count = [0]

        def side_effect(query, params=None):
            call_count[0] += 1
            result = MagicMock()
            if call_count[0] == 1:  # Fetch legs
                result.fetchall.return_value = legs
            elif call_count[0] == 2:  # Get bankroll
                result.fetchone.return_value = mock_row(preference_value={"value": 5000})
            elif call_count[0] == 3:  # Insert accumulator
                result.fetchone.return_value = None
            return result

        mock_db.execute.side_effect = side_effect

        service = RecommendationService(mock_db)
        # Both legs price at p ~= 0.605 / 0.655 from their own EV and odds;
        # the old 0.65 default compared the headline confidence instead.
        acc = service.build_accumulator(min_legs=2, max_legs=5, confidence_threshold=0.60)

        assert len(acc.legs) == 2
        assert acc.total_odds == round(1.85 * 1.65, 4)
        assert acc.combined_probability == round((1.12 / 1.85) * (1.08 / 1.65), 6)
        assert acc.legs[0].model_probability == pytest.approx(1.12 / 1.85)

    def test_selection_probability_ignores_headline_confidence(self):
        from services.recommendation_service import selection_probability

        assert selection_probability(0.12, 1.85) == pytest.approx(1.12 / 1.85)
        assert selection_probability(0.0, 1.0) is None  # invalid price
        assert selection_probability(None, 2.0) is None
        assert selection_probability(5.0, 2.0) is None  # implied p > 1: corrupt pair

    @staticmethod
    def _acc_row(mock_row, *, sport, bet_type, odds, ev, selection="home", team="A"):
        return mock_row(
            recommendation_id=uuid.uuid4(),
            match_id=uuid.uuid4(),
            sport=sport,
            match_date=datetime(2025, 3, 15, 15, 0),
            league_name="League",
            home_team=team,
            away_team="B",
            bet_type=bet_type,
            selection=selection,
            odds_at_recommendation=odds,
            bookmaker="book",
            confidence_rating="high",
            expected_value=ev,
            recommended_stake=10.0,
            reasoning="r",
            model_confidence=0.99,
        )

    def _run_accumulator(self, mock_db, mock_row, legs, **kwargs):
        from services.recommendation_service import RecommendationService

        calls = [0]

        def side_effect(query, params=None):
            calls[0] += 1
            result = MagicMock()
            if calls[0] == 1:
                result.fetchall.return_value = legs
            elif calls[0] == 2:
                result.fetchone.return_value = mock_row(preference_value=1000)
            return result

        mock_db.execute.side_effect = side_effect
        return RecommendationService(mock_db).build_accumulator(**kwargs)

    def test_accumulator_skips_disabled_streams(self, mock_db, mock_row, mock_settings):
        legs = [
            self._acc_row(mock_row, sport="soccer", bet_type="btts", odds=2.2, ev=0.15, selection="yes", team="A"),
            # Disabled stream (MMA moneyline): highest headline confidence in
            # the pool, but must never become an accumulator leg.
            self._acc_row(mock_row, sport="mma", bet_type="moneyline", odds=2.2, ev=0.15, team="C"),
            self._acc_row(mock_row, sport="soccer", bet_type="btts", odds=2.2, ev=0.15, selection="yes", team="E"),
        ]
        acc = self._run_accumulator(
            mock_db, mock_row, legs, min_legs=2, max_legs=5, min_total_odds=2.0, max_total_odds=10.0,
            confidence_threshold=0.50,
        )  # fmt: skip
        assert [leg.match_info.home_team for leg in acc.legs] == ["A", "E"]
        assert acc.total_odds == pytest.approx(2.2 * 2.2, abs=1e-4)

    def test_accumulator_respects_max_total_odds(self, mock_db, mock_row, mock_settings):
        legs = [
            self._acc_row(mock_row, sport="soccer", bet_type="btts", odds=2.2, ev=0.15, selection="yes", team="A"),
            self._acc_row(mock_row, sport="soccer", bet_type="btts", odds=2.2, ev=0.15, selection="yes", team="E"),
            self._acc_row(mock_row, sport="soccer", bet_type="btts", odds=2.2, ev=0.15, selection="yes", team="F"),
        ]
        acc = self._run_accumulator(
            mock_db, mock_row, legs, min_legs=2, max_legs=5, min_total_odds=2.0, max_total_odds=10.0,
            confidence_threshold=0.50,
        )  # fmt: skip
        # 2.2 ** 3 = 10.648 > 10: the third leg is skipped, not silently
        # appended over the caller's ceiling as the old len<min_legs branch did.
        assert len(acc.legs) == 2
        assert acc.total_odds <= 10.0

    def test_accumulator_refuses_a_total_below_the_requested_minimum(self, mock_db, mock_row, mock_settings):
        legs = [
            self._acc_row(mock_row, sport="soccer", bet_type="btts", odds=1.2, ev=0.10, selection="yes", team="A"),
            self._acc_row(mock_row, sport="soccer", bet_type="btts", odds=1.2, ev=0.10, selection="yes", team="E"),
        ]
        with pytest.raises(ValueError, match="minimum total odds"):
            self._run_accumulator(
                mock_db, mock_row, legs, min_legs=2, max_legs=5, min_total_odds=2.0, max_total_odds=10.0,
                confidence_threshold=0.50,
            )  # fmt: skip

    def test_accumulator_confidence_rating(self):
        from services.recommendation_service import RecommendationService

        assert RecommendationService._get_accumulator_confidence(0.6) == "high"
        assert RecommendationService._get_accumulator_confidence(0.4) == "medium"
        assert RecommendationService._get_accumulator_confidence(0.2) == "low"
