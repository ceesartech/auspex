-- 029: Indexes for the serving/read paths and the ledger retention job.
--
-- WHY (2026-12-06 correctness/perf pass):
--   * /api/v1/predictions/upcoming and /predictions/match/{id} use
--     DISTINCT ON (match_id, prediction_type) ORDER BY created_at DESC.
--     The existing (match_id, model_name, model_version) index cannot serve
--     that sort, so every request sorted the per-match prediction rows.
--   * The recommendation generators' best-price pick and the gate consensus
--     both scan odds by (match_id, market_type, selection, line) with
--     is_live = false. They had only (match_id, bookmaker, market_type) and
--     a covering index without selection/line, so each selection re-scanned
--     the match's odds rows.
--   * The new daily prune_bet_decisions job deletes decision='pass' rows
--     older than the retention window. A partial index keeps that scan off
--     the whole append-only ledger.
--
-- These are read-path indexes only; no row is rewritten. The odds index is
-- the largest (about 1.1M rows on prod at 2026-12); apply this file in a
-- quiet window if the build's write lock matters. The code works without
-- the indexes, just slower.
--
-- Idempotent: every statement is IF NOT EXISTS.

BEGIN;

CREATE INDEX IF NOT EXISTS idx_predictions_match_type_created
    ON predictions (match_id, prediction_type, created_at DESC);

-- Matches the generators' DISTINCT ON key exactly: COALESCE(line, -1) is
-- how an unlined market (NULL line) is grouped, and is_live=false is the
-- pre-match series. INCLUDE keeps the projected columns in the index so a
-- best-price pick can be index-only.
CREATE INDEX IF NOT EXISTS idx_odds_best_price_lookup
    ON odds (match_id, market_type, selection, COALESCE(line, -1))
    INCLUDE (bookmaker, odds_decimal, last_seen_at, timestamp)
    WHERE is_live = false;

CREATE INDEX IF NOT EXISTS idx_bet_decisions_pass_evaluated_at
    ON bet_decisions (evaluated_at)
    WHERE decision = 'pass';

COMMIT;
