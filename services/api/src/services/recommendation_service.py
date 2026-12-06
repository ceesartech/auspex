"""Recommendation service - value bet detection, Kelly criterion, accumulators"""

import logging
import math
import uuid
from datetime import datetime
from typing import List, Optional

from models.responses import AccumulatorResponse, MatchInfo, RecommendationResponse
from services.decision_engine import gate_for
from sqlalchemy import text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


def selection_probability(expected_value, odds_decimal) -> Optional[float]:
    """The model probability the recommendation was priced on.

    Generators write EV = p * odds - 1, so p = (EV + 1) / odds. The joined
    predictions.confidence is the HEADLINE market's max-class confidence, not
    the probability of the recommended selection: for a 1X2 draw pick it
    reports the favourite's confidence (e.g. 0.72) as the draw probability.
    Deriving p from the rec's own EV and price is exact for non-push markets;
    for an Asian handicap with an integer line the stored EV includes the
    refunded push mass, so this is a slight overstatement of the win
    probability (the same convention the generator uses for its gap cap).

    Returns None for malformed or non-positive prices so callers can omit the
    field rather than display a misleading one.
    """
    try:
        odds = float(odds_decimal)
        ev = float(expected_value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(odds) or not math.isfinite(ev) or odds <= 1.0:
        return None
    probability = (ev + 1.0) / odds
    # An implied p outside (0, 1] means the stored EV/price pair is corrupt;
    # report "unknown" rather than display 100% (or a negative probability).
    if not 0.0 < probability <= 1.0 + 1e-9:
        return None
    return min(1.0, probability)


class RecommendationService:
    """Service for generating betting recommendations"""

    def __init__(self, db: Session):
        self.db = db

    def get_active_recommendations(
        self,
        confidence_level: Optional[str] = None,
        market_type: Optional[str] = None,
        min_odds: Optional[float] = None,
        max_odds: Optional[float] = None,
        limit: int = 20,
        user_id: Optional[str] = None,
    ) -> List[RecommendationResponse]:
        """Get active betting recommendations (pending/placed, pre-kickoff)."""

        # Query the base tables rather than vw_active_recommendations: the
        # view does not expose br.match_id or l.sport, and the service was
        # filling MatchInfo.match_id with the RECOMMENDATION id (a different
        # UUID), so every consumer that links or joins on the match id landed
        # on a non-existent match. The view's ORDER BY is also not guaranteed
        # through an outer WHERE/LIMIT; order explicitly here.
        query = text(
            """
            SELECT br.id AS recommendation_id, m.id AS match_id, l.sport AS sport,
                   m.match_date, l.name AS league_name,
                   ht.name AS home_team, at.name AS away_team,
                   br.bet_type, br.selection,
                   br.odds_at_recommendation, br.bookmaker, br.confidence_rating,
                   br.expected_value, br.recommended_stake, br.reasoning,
                   br.status
            FROM betting_recommendations br
            JOIN predictions p ON br.prediction_id = p.id
            JOIN matches m ON br.match_id = m.id
            JOIN leagues l ON m.league_id = l.id
            JOIN teams ht ON m.home_team_id = ht.id
            JOIN teams at ON m.away_team_id = at.id
            WHERE br.status IN ('pending', 'placed')
            AND m.match_date > NOW()
            AND (:confidence_level IS NULL OR UPPER(br.confidence_rating) = :confidence_level)
            AND (:market_type IS NULL OR br.bet_type = :market_type)
            AND (:min_odds IS NULL OR br.odds_at_recommendation >= :min_odds)
            AND (:max_odds IS NULL OR br.odds_at_recommendation <= :max_odds)
            ORDER BY br.expected_value DESC NULLS LAST, br.created_at DESC
            LIMIT :limit
        """
        )

        results = self.db.execute(
            query,
            {
                # SQL above does UPPER(confidence_rating), so the bind value
                # must also be uppercased — otherwise no row matches.
                "confidence_level": confidence_level.upper() if confidence_level else None,
                "market_type": market_type,
                "min_odds": min_odds,
                "max_odds": max_odds,
                "limit": limit,
            },
        ).fetchall()

        recommendations = []
        for row in results:
            recommendations.append(
                RecommendationResponse(
                    recommendation_id=str(row.recommendation_id),
                    match_info=MatchInfo(
                        match_id=str(row.match_id),
                        league_name=row.league_name,
                        home_team=row.home_team,
                        away_team=row.away_team,
                        match_date=row.match_date,
                        venue=None,
                    ),
                    market_type=row.bet_type,
                    outcome=row.selection,
                    recommended_odds=float(row.odds_at_recommendation),
                    recommended_stake=float(row.recommended_stake or 0),
                    expected_value=float(row.expected_value or 0),
                    confidence_level=row.confidence_rating or "medium",
                    reasoning=row.reasoning or "",
                    expires_at=row.match_date,
                    sport=row.sport,
                    model_probability=selection_probability(row.expected_value, row.odds_at_recommendation),
                )
            )

        # Merge in horse-racing recs (separate schema: race_recommendations).
        # They share the RecommendationResponse shape via _horse_racing_recs.
        recommendations.extend(
            self._horse_racing_recs(
                confidence_level=confidence_level,
                market_type=market_type,
                min_odds=min_odds,
                max_odds=max_odds,
                limit=limit,
            )
        )
        recommendations.sort(key=lambda r: r.expected_value, reverse=True)
        return recommendations[:limit]

    def _horse_racing_recs(
        self,
        *,
        confidence_level: Optional[str] = None,
        market_type: Optional[str] = None,
        min_odds: Optional[float] = None,
        max_odds: Optional[float] = None,
        min_ev: Optional[float] = None,
        limit: int = 20,
    ) -> List[RecommendationResponse]:
        """Active horse-racing win recommendations, mapped into the
        unified RecommendationResponse shape so they appear in the
        general /recommendations feed alongside team sports.

        Horse racing lives in its own schema (race_recommendations +
        race_predictions + races + race_entrants + horses). The 'win'
        market is the only one generated today; a non-'win' market_type
        filter therefore yields nothing.
        """
        # Horse racing only has the 'win' market. If the caller filters
        # to a different market, there are no horse-racing matches.
        if market_type is not None and market_type != "win":
            return []

        query = text(
            """
            SELECT rec.id            AS recommendation_id,
                   r.id              AS race_id,
                   r.race_date,
                   r.track_name,
                   r.race_number,
                   h.name            AS horse_name,
                   rec.odds_at_recommendation,
                   rec.confidence_rating,
                   rec.expected_value,
                   rec.recommended_stake,
                   rec.reasoning,
                   rp.confidence     AS consensus_prob
            FROM race_recommendations rec
            JOIN races r          ON r.id = rec.race_id
            JOIN race_entrants e  ON e.id = rec.entrant_id
            JOIN horses h         ON h.id = e.horse_id
            LEFT JOIN race_predictions rp ON rp.id = rec.race_prediction_id
            WHERE rec.status IN ('pending', 'placed', 'won')
              AND rec.bet_type = 'win'
              AND r.race_date > NOW()
              AND (:confidence_level IS NULL OR UPPER(rec.confidence_rating) = :confidence_level)
              AND (:min_odds IS NULL OR rec.odds_at_recommendation >= :min_odds)
              AND (:max_odds IS NULL OR rec.odds_at_recommendation <= :max_odds)
              AND (:min_ev IS NULL OR rec.expected_value >= :min_ev)
            ORDER BY rec.expected_value DESC
            LIMIT :limit
            """
        )
        rows = self.db.execute(
            query,
            {
                "confidence_level": confidence_level.upper() if confidence_level else None,
                "min_odds": min_odds,
                "max_odds": max_odds,
                "min_ev": min_ev,
                "limit": limit,
            },
        ).fetchall()

        out: List[RecommendationResponse] = []
        for row in rows:
            league = row.track_name + (f" R{row.race_number}" if row.race_number else "")
            out.append(
                RecommendationResponse(
                    recommendation_id=str(row.recommendation_id),
                    match_info=MatchInfo(
                        match_id=str(row.race_id),
                        league_name=league,
                        home_team=row.horse_name,
                        away_team="Field",
                        match_date=row.race_date,
                        venue=None,
                    ),
                    market_type="win",
                    outcome=row.horse_name,
                    recommended_odds=float(row.odds_at_recommendation),
                    recommended_stake=float(row.recommended_stake or 0),
                    expected_value=float(row.expected_value or 0),
                    confidence_level=row.confidence_rating or "medium",
                    reasoning=row.reasoning or "",
                    expires_at=row.race_date,
                    sport="horse_racing",
                    model_probability=(float(row.consensus_prob) if row.consensus_prob is not None else None),
                )
            )
        return out

    def get_high_value_recommendations(
        self,
        min_ev: float = 0.05,
        limit: int = 10,
        user_id: Optional[str] = None,
    ) -> List[RecommendationResponse]:
        """Get highest expected value recommendations"""

        query = text(
            """
            SELECT br.id as recommendation_id, m.id as match_id,
                   l.sport as sport, m.match_date,
                   l.name as league_name, ht.name as home_team,
                   at.name as away_team, br.bet_type, br.selection,
                   br.odds_at_recommendation, br.bookmaker,
                   br.confidence_rating, br.expected_value,
                   br.recommended_stake, br.reasoning
            FROM betting_recommendations br
            JOIN predictions p ON br.prediction_id = p.id
            JOIN matches m ON br.match_id = m.id
            JOIN leagues l ON m.league_id = l.id
            JOIN teams ht ON m.home_team_id = ht.id
            JOIN teams at ON m.away_team_id = at.id
            WHERE br.status IN ('pending', 'placed')
            AND m.match_date > NOW()
            AND br.expected_value >= :min_ev
            ORDER BY br.expected_value DESC
            LIMIT :limit
        """
        )

        results = self.db.execute(query, {"min_ev": min_ev, "limit": limit}).fetchall()

        recommendations = []
        for row in results:
            recommendations.append(
                RecommendationResponse(
                    recommendation_id=str(row.recommendation_id),
                    match_info=MatchInfo(
                        match_id=str(row.match_id),
                        league_name=row.league_name,
                        home_team=row.home_team,
                        away_team=row.away_team,
                        match_date=row.match_date,
                        venue=None,
                    ),
                    market_type=row.bet_type,
                    outcome=row.selection,
                    recommended_odds=float(row.odds_at_recommendation),
                    recommended_stake=float(row.recommended_stake or 0),
                    expected_value=float(row.expected_value or 0),
                    confidence_level=row.confidence_rating or "medium",
                    reasoning=row.reasoning or "",
                    expires_at=row.match_date,
                    sport=row.sport,
                    model_probability=selection_probability(row.expected_value, row.odds_at_recommendation),
                )
            )

        # Merge in high-EV horse-racing recs so the unified "High Value
        # Bets" list spans every sport.
        recommendations.extend(self._horse_racing_recs(min_ev=min_ev, limit=limit))
        recommendations.sort(key=lambda r: r.expected_value, reverse=True)
        return recommendations[:limit]

    def build_accumulator(
        self,
        min_legs: int = 2,
        max_legs: int = 5,
        min_total_odds: float = 2.0,
        max_total_odds: float = 10.0,
        confidence_threshold: float = 0.65,
        user_id: Optional[str] = None,
    ) -> AccumulatorResponse:
        """Build optimized accumulator bet using available recommendations"""

        # Fetch a value-ordered candidate pool. The SQL confidence filter is a
        # coarse superset of the per-selection filter below (a headline
        # max-class confidence is always >= the recommended selection's own
        # probability), so it cheaply bounds the scan without excluding a
        # valid leg.
        query = text(
            """
            SELECT br.id as recommendation_id, m.id as match_id,
                   l.sport as sport, m.match_date, l.name as league_name,
                   ht.name as home_team, at.name as away_team,
                   br.bet_type, br.selection, br.odds_at_recommendation,
                   br.bookmaker, br.confidence_rating,
                   br.expected_value, br.recommended_stake, br.reasoning
            FROM betting_recommendations br
            JOIN predictions p ON br.prediction_id = p.id
            JOIN matches m ON br.match_id = m.id
            JOIN leagues l ON m.league_id = l.id
            JOIN teams ht ON m.home_team_id = ht.id
            JOIN teams at ON m.away_team_id = at.id
            WHERE br.status = 'pending'
            AND m.match_date > NOW()
            AND p.confidence >= :confidence_threshold
            ORDER BY br.expected_value DESC NULLS LAST, p.confidence DESC
            LIMIT :max_candidates
        """
        )

        max_candidates = max(50, max_legs * 10)
        results = self.db.execute(
            query,
            {"confidence_threshold": confidence_threshold, "max_candidates": max_candidates},
        ).fetchall()

        if len(results) < min_legs:
            raise ValueError(f"Not enough qualifying recommendations. Found {len(results)}, need {min_legs}.")

        # Select legs optimizing for expected value while enforcing one leg per
        # match_id (correlated same-match legs invalidate the independence
        # assumption), the stream gates, and the caller's odds bounds.
        selected_legs: List = []
        seen_match_ids: set = set()
        total_odds = 1.0
        combined_prob = 1.0

        for row in results:
            match_key = str(row.match_id) if getattr(row, "match_id", None) is not None else None
            if match_key is not None and match_key in seen_match_ids:
                continue

            sport = (getattr(row, "sport", None) or "").strip().lower()
            bet_type = (row.bet_type or "").strip().lower()
            gate = gate_for(sport, bet_type)
            if not gate.enabled:
                continue

            leg_odds = float(row.odds_at_recommendation)
            leg_ev = float(row.expected_value or 0.0)
            leg_prob = selection_probability(leg_ev, leg_odds)
            if leg_prob is None or leg_prob < confidence_threshold:
                continue
            if gate.max_odds is not None and leg_odds >= gate.max_odds:
                continue
            if gate.max_ev is not None and leg_ev > gate.max_ev:
                continue

            new_total = total_odds * leg_odds
            if new_total > max_total_odds:
                continue

            selected_legs.append(row)
            if match_key is not None:
                seen_match_ids.add(match_key)
            total_odds = new_total
            combined_prob *= leg_prob

            if len(selected_legs) >= max_legs:
                break

        if len(selected_legs) < min_legs:
            raise ValueError(
                f"Could not build an accumulator with {min_legs}-{max_legs} legs under "
                f"total odds {min_total_odds:.2f}-{max_total_odds:.2f}. Best total odds: {total_odds:.2f}"
            )
        if total_odds < min_total_odds:
            raise ValueError(
                f"Could not reach the requested minimum total odds {min_total_odds:.2f} "
                f"within {max_legs} legs. Best total odds: {total_odds:.2f}"
            )

        # Calculate Kelly criterion for accumulator, bounded by the global
        # 2.5% MAX_STAKE_FRACTION cap shared with scripts/rec_gating.py.
        ev = combined_prob * total_odds - 1
        kelly_stake = max(0.0, ev / (total_odds - 1)) if total_odds > 1 else 0.0
        capped_fraction = min(kelly_stake * 0.25, 0.025)

        # Get user bankroll preference for stake calculation
        bankroll = self._get_user_bankroll()
        recommended_stake = round(bankroll * capped_fraction, 2)

        # Create accumulator in database
        acc_id = self._create_accumulator(selected_legs, total_odds, recommended_stake, combined_prob, ev)

        # Build leg responses
        leg_responses = []
        for row in selected_legs:
            leg_responses.append(
                RecommendationResponse(
                    recommendation_id=str(row.recommendation_id),
                    match_info=MatchInfo(
                        match_id=str(row.match_id),
                        league_name=row.league_name,
                        home_team=row.home_team,
                        away_team=row.away_team,
                        match_date=row.match_date,
                        venue=None,
                    ),
                    market_type=row.bet_type,
                    outcome=row.selection,
                    recommended_odds=float(row.odds_at_recommendation),
                    recommended_stake=float(row.recommended_stake or 0),
                    expected_value=float(row.expected_value or 0),
                    confidence_level=row.confidence_rating or "medium",
                    reasoning=row.reasoning or "",
                    expires_at=row.match_date,
                    sport=getattr(row, "sport", None),
                    model_probability=selection_probability(row.expected_value, row.odds_at_recommendation),
                )
            )

        return AccumulatorResponse(
            accumulator_id=str(acc_id),
            legs=leg_responses,
            total_odds=round(total_odds, 4),
            recommended_stake=recommended_stake,
            potential_return=round(recommended_stake * total_odds, 2),
            combined_probability=round(combined_prob, 6),
            expected_value=round(ev, 4),
            confidence_level=self._get_accumulator_confidence(combined_prob),
        )

    def _get_user_bankroll(self) -> float:
        """Get user bankroll from preferences"""
        query = text(
            """
            SELECT preference_value FROM user_preferences
            WHERE preference_key = 'bankroll'
        """
        )
        result = self.db.execute(query).fetchone()
        if result and result.preference_value:
            val = result.preference_value
            if isinstance(val, dict):
                return float(val.get("value", 1000))
            return float(val)
        return 1000.0

    def _create_accumulator(self, legs, total_odds: float, stake: float, combined_prob: float, ev: float) -> uuid.UUID:
        """Create accumulator and legs in database"""
        acc_id = uuid.uuid4()

        query = text(
            """
            INSERT INTO accumulators (id, name, total_odds, stake, potential_return,
                                      status, confidence_rating, reasoning)
            VALUES (:id, :name, :total_odds, :stake, :potential_return,
                    'pending', :confidence_rating, :reasoning)
        """
        )

        self.db.execute(
            query,
            {
                "id": str(acc_id),
                "name": f"Auto-Accumulator {datetime.utcnow().strftime('%Y-%m-%d %H:%M')}",
                "total_odds": total_odds,
                "stake": stake,
                "potential_return": round(stake * total_odds, 2),
                "confidence_rating": self._get_accumulator_confidence(combined_prob),
                "reasoning": f"{len(legs)}-fold accumulator. Combined probability: {combined_prob:.4f}, EV: {ev:.4f}",
            },
        )

        for i, leg in enumerate(legs):
            leg_query = text(
                """
                INSERT INTO accumulator_legs (accumulator_id, recommendation_id, leg_order)
                VALUES (:acc_id, :rec_id, :leg_order)
            """
            )
            self.db.execute(
                leg_query,
                {
                    "acc_id": str(acc_id),
                    "rec_id": str(leg.recommendation_id),
                    "leg_order": i + 1,
                },
            )

        self.db.commit()
        return acc_id

    @staticmethod
    def _get_accumulator_confidence(combined_prob: float) -> str:
        """Map combined probability to confidence rating"""
        if combined_prob >= 0.5:
            return "high"
        elif combined_prob >= 0.3:
            return "medium"
        else:
            return "low"
