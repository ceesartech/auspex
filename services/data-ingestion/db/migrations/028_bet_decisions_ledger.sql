-- Migration 028: Append-only bet_decisions audit ledger.
--
-- Why: scripts/generate_recommendations*.py deletes and re-inserts pending rows
-- in betting_recommendations every 15 minutes, erasing the history of rejected
-- candidates (stale quotes, gap-cap rejects, odds-cap rejects, disabled streams)
-- and making post-hoc policy replay incomplete.
--
-- Design:
--   * Strictly append-only audit log of every decision evaluation (`bet` or `pass`).
--   * Stores policy_version (hash of rec_gating GATES + caps) and gate_snapshot so
--     every historical decision is reproducible even after gate rules change.
--   * Stores match_id and prediction_id as unconstrained UUID correlation IDs
--     (NOT foreign keys to matches/predictions) so append-only audit history
--     never mutates or blocks fixture merge/cleanup tools that introspect
--     pg_constraint FKs on matches, and API callers can log synthetic IDs.

CREATE TABLE IF NOT EXISTS bet_decisions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    evaluated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    source VARCHAR(40) NOT NULL DEFAULT 'api_evaluate',
    sport VARCHAR(32) NOT NULL,
    match_id UUID NULL,
    prediction_id UUID NULL,
    bet_type VARCHAR(64) NOT NULL,
    selection VARCHAR(128) NOT NULL,
    bookmaker VARCHAR(64) NULL,
    model_prob DOUBLE PRECISION NULL,
    market_consensus_prob DOUBLE PRECISION NULL,
    odds_decimal DOUBLE PRECISION NULL,
    odds_age_hours DOUBLE PRECISION NULL,
    expected_value DOUBLE PRECISION NULL,
    edge_gap DOUBLE PRECISION NULL,
    decision VARCHAR(16) NOT NULL CHECK (decision IN ('bet', 'pass')),
    reject_reason VARCHAR(120) NULL,
    policy_version VARCHAR(32) NOT NULL,
    kelly_fraction DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    recommended_stake DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    bankroll_snapshot DOUBLE PRECISION NULL,
    gate_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
    context JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_bet_decisions_evaluated_at
    ON bet_decisions (evaluated_at DESC);

CREATE INDEX IF NOT EXISTS idx_bet_decisions_sport_market_decision
    ON bet_decisions (sport, bet_type, decision, evaluated_at DESC);

CREATE INDEX IF NOT EXISTS idx_bet_decisions_match_id
    ON bet_decisions (match_id)
    WHERE match_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_bet_decisions_reject_reason
    ON bet_decisions (reject_reason, evaluated_at DESC)
    WHERE reject_reason IS NOT NULL;
