"""Auspex end-to-end pipeline DAG.

Runs every 15 minutes:
  1. fetch upcoming fixtures from ESPN (free API)
  2. compute features for any new scheduled matches
  3. precompute predictions + fire Telegram alerts on high-confidence

Retraining is a separate weekly DAG (retrain_models.py). Historical
ingestion (football-data, StatsBomb) is one-shot via bootstrap.sh — we
don't re-run it on a schedule.

Horse racing is switched by sport_switches.HORSE_RACING_ENABLED (dormant
since 2026-11-01): off, its seven tasks are not created and one
drain_horse_racing task settles the recs still pending — see that module
for what changes and how to re-enable.

This DAG shells out to the /app/scripts/*.py we've already smoke-tested,
which means the same logic runs whether you invoke it manually
(`docker compose exec api python /app/scripts/...`) or via Airflow.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG
from airflow.utils.trigger_rule import TriggerRule
from alerting import notify_failure  # shared Telegram failure alerting
from sport_switches import HORSE_RACING_ENABLED

default_args = {
    "owner": "auspex",
    "on_failure_callback": notify_failure,
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="auspex_pipeline",
    description="Fetch fixtures, compute features, predict, notify (every 15 min)",
    default_args=default_args,
    start_date=datetime(2025, 1, 1),
    schedule="*/15 * * * *",
    catchup=False,
    max_active_runs=1,
    tags=["auspex", "pipeline"],
) as dag:

    # Airflow workers don't have the api code, but the api container does.
    # We exec into it via docker on the host. For this to work, the
    # docker socket must be mounted into the airflow image (which it
    # already is per docker-compose.yml's airflow-scheduler service).
    DOCKER_EXEC = "docker compose -f /opt/auspex/docker-compose.yml exec -T api"

    # ── Sport branches ─────────────────────────────────────────────
    # fetch_upcoming_* exit 3 (fetch_upcoming.IDENTITY_STATS) when they
    # REFUSE a write that would corrupt a fixture — an ESPN id whose team
    # pair drifted (ForkRefused, forks_refused), both sides resolving to one
    # team (same_team), a soccer header score its own scoring plays
    # contradict (score_mismatch), a postponement / cancellation whose
    # ESPN id names a row that drifted (status_refused), an MMA bout
    # with no winner (a draw or a no contest) whose kind ESPN's two APIs
    # disagree on or that would change a recorded result's kind
    # (no_winner_refused), or an MMA result ESPN reports final while the
    # row at its slot is 'cancelled' on purpose (results_refused; the row
    # stays as it is and the result is not recorded: a fought bout sat
    # cancelled for 21 days when this was only a WARNING) — or when an
    # MMA bout the scoreboard shows with no winner is still unconfirmed by
    # ESPN's core API 12 hours after kickoff (no_winner_unconfirmed; not
    # written, retried every sweep), or when team identity needs a person:
    # a club inserted as its own row because another ESPN team holds its
    # name (team_namesakes; written, counted once), or an ESPN team id
    # conflict (team_conflicts; that competition is skipped). Either way
    # only after committing everything else in the sweep. A placeholder
    # slot, a filled knockout slot or a re-drawn tennis/MMA slot is skipped
    # or resolved by teams, never refused (an MMA slot ESPN draws back is
    # re-opened: fetch_upcoming.REDRAW_RELEASE_SQL). So
    # every compute_features* runs ALL_DONE: one bad fixture pages (the
    # fetch task fails) but never stops a whole sport's features,
    # predictions and recommendations — the FC Juárez fork lasted 11 days.
    # retries=0 on the fetch tasks: a refusal is deterministic and
    # fetch_day already retries ESPN itself.

    # ── Soccer branch (the original pipeline) ──────────────────────
    fetch_upcoming = BashOperator(
        task_id="fetch_upcoming",
        retries=0,
        bash_command=f"{DOCKER_EXEC} python /app/scripts/fetch_upcoming.py --sport soccer --days 14",
    )

    compute_features = BashOperator(
        task_id="compute_features",
        trigger_rule=TriggerRule.ALL_DONE,
        bash_command=f"{DOCKER_EXEC} python /app/scripts/compute_features.py --days 14",
    )

    precompute_predictions = BashOperator(
        task_id="precompute_predictions",
        bash_command=f"{DOCKER_EXEC} python /app/scripts/precompute_predictions.py --days 14",
    )

    # Turn the per-market predictions into value-bet recommendations by
    # comparing them against the latest ingested odds. Reads the most recent
    # odds snapshot — fetch_live_odds runs on its own cadence (its quota cost
    # makes it a poor fit for the 15-min loop), so recommendations are as
    # fresh as the last odds pull.
    generate_recommendations = BashOperator(
        task_id="generate_recommendations",
        bash_command=f"{DOCKER_EXEC} python /app/scripts/generate_recommendations.py --days 14",
    )

    fetch_upcoming >> compute_features >> precompute_predictions >> generate_recommendations

    # ── NHL branch (Phase 4a: full ingest → features → predictions) ─
    # Predict task runs all 4 NHL ensembles (moneyline, regulation,
    # puck-line, total) per match via the Phase 4a TASKS registry and
    # writes one prediction row per task. High-confidence NHL picks
    # are pushed onto the same shared Redis queue as soccer picks; the
    # send_pipeline_digest task downstream drains both into one
    # combined Telegram message.
    fetch_upcoming_nhl = BashOperator(
        task_id="fetch_upcoming_nhl",
        retries=0,
        bash_command=f"{DOCKER_EXEC} python /app/scripts/fetch_upcoming.py --sport nhl --days 14",
    )

    compute_features_nhl = BashOperator(
        task_id="compute_features_nhl",
        trigger_rule=TriggerRule.ALL_DONE,
        bash_command=f"{DOCKER_EXEC} python /app/scripts/compute_features_nhl.py --days 14",
    )

    precompute_predictions_nhl = BashOperator(
        task_id="precompute_predictions_nhl",
        bash_command=f"{DOCKER_EXEC} python /app/scripts/precompute_predictions_nhl.py --days 14",
    )

    # Phase 4e: per-market NHL value-bet recommendations. Reads the
    # NHL predictions just written above, joins them to the latest
    # bookmaker odds, emits a betting_recommendations row + a digest
    # alert for every pick that clears the EV + prob thresholds.
    # Soccer has the same task at line 71.
    generate_recommendations_nhl = BashOperator(
        task_id="generate_recommendations_nhl",
        bash_command=f"{DOCKER_EXEC} python /app/scripts/generate_recommendations_nhl.py --days 14",
    )

    fetch_upcoming_nhl >> compute_features_nhl >> precompute_predictions_nhl >> generate_recommendations_nhl

    # ── NBA branch (Phase 6b: ingestion + features) ───────────────
    # Predictions + recommendations land in subsequent commits once
    # the training corpus is in place.
    fetch_upcoming_nba = BashOperator(
        task_id="fetch_upcoming_nba",
        retries=0,
        bash_command=f"{DOCKER_EXEC} python /app/scripts/fetch_upcoming.py --sport nba --days 14",
    )

    compute_features_nba = BashOperator(
        task_id="compute_features_nba",
        trigger_rule=TriggerRule.ALL_DONE,
        bash_command=f"{DOCKER_EXEC} python /app/scripts/compute_features_nba.py --days 14",
    )

    precompute_predictions_nba = BashOperator(
        task_id="precompute_predictions_nba",
        bash_command=f"{DOCKER_EXEC} python /app/scripts/precompute_predictions_nba.py --days 14",
    )

    # NBA value-bet recommendations. Compares the model's per-market
    # probabilities (moneyline + spread + total) against the best
    # available bookmaker price and writes positive-EV picks to
    # betting_recommendations with quarter-Kelly sizing. Spread + total
    # only recommend at the closing line the model was trained on
    # (line-as-feature design — see scripts/generate_recommendations_nba.py
    # docstring for why).
    generate_recommendations_nba = BashOperator(
        task_id="generate_recommendations_nba",
        bash_command=f"{DOCKER_EXEC} python /app/scripts/generate_recommendations_nba.py --days 14",
    )

    fetch_upcoming_nba >> compute_features_nba >> precompute_predictions_nba >> generate_recommendations_nba

    # ── NFL branch (Phase 10: end-to-end pipeline) ────────────────
    # Same chain shape as NBA: ingest → features → precompute → recs.
    # Spread + total recommendations are gated on the closing line
    # (line-as-feature design — see
    # scripts/generate_recommendations_nfl.py docstring).
    fetch_upcoming_nfl = BashOperator(
        task_id="fetch_upcoming_nfl",
        retries=0,
        bash_command=f"{DOCKER_EXEC} python /app/scripts/fetch_upcoming.py --sport nfl --days 14",
    )

    compute_features_nfl = BashOperator(
        task_id="compute_features_nfl",
        trigger_rule=TriggerRule.ALL_DONE,
        bash_command=f"{DOCKER_EXEC} python /app/scripts/compute_features_nfl.py --days 14",
    )

    precompute_predictions_nfl = BashOperator(
        task_id="precompute_predictions_nfl",
        bash_command=f"{DOCKER_EXEC} python /app/scripts/precompute_predictions_nfl.py --days 14",
    )

    generate_recommendations_nfl = BashOperator(
        task_id="generate_recommendations_nfl",
        bash_command=f"{DOCKER_EXEC} python /app/scripts/generate_recommendations_nfl.py --days 14",
    )

    fetch_upcoming_nfl >> compute_features_nfl >> precompute_predictions_nfl >> generate_recommendations_nfl

    # ── Tennis branch (T4: end-to-end pipeline) ───────────────────
    # First 1v1 sport. Single market in v1 (moneyline) — total games
    # + set-betting land in v2 once linescore parsing is in place.
    fetch_upcoming_tennis = BashOperator(
        task_id="fetch_upcoming_tennis",
        retries=0,
        bash_command=f"{DOCKER_EXEC} python /app/scripts/fetch_upcoming.py --sport tennis --days 14",
    )

    compute_features_tennis = BashOperator(
        task_id="compute_features_tennis",
        trigger_rule=TriggerRule.ALL_DONE,
        bash_command=f"{DOCKER_EXEC} python /app/scripts/compute_features_tennis.py --days 14",
    )

    precompute_predictions_tennis = BashOperator(
        task_id="precompute_predictions_tennis",
        bash_command=f"{DOCKER_EXEC} python /app/scripts/precompute_predictions_tennis.py --days 14",
    )

    generate_recommendations_tennis = BashOperator(
        task_id="generate_recommendations_tennis",
        bash_command=f"{DOCKER_EXEC} python /app/scripts/generate_recommendations_tennis.py --days 14",
    )

    fetch_upcoming_tennis >> compute_features_tennis >> precompute_predictions_tennis >> generate_recommendations_tennis

    # ── MMA branch (M4: end-to-end pipeline) ──────────────────────
    # Second 1v1 sport (UFC). Single market in v1 (moneyline) —
    # method-of-victory / round-group are MMA specialty markets
    # deferred to v2 (separate models).
    fetch_upcoming_mma = BashOperator(
        task_id="fetch_upcoming_mma",
        retries=0,
        bash_command=f"{DOCKER_EXEC} python /app/scripts/fetch_upcoming.py --sport mma --days 14",
    )

    compute_features_mma = BashOperator(
        task_id="compute_features_mma",
        trigger_rule=TriggerRule.ALL_DONE,
        bash_command=f"{DOCKER_EXEC} python /app/scripts/compute_features_mma.py --days 14",
    )

    precompute_predictions_mma = BashOperator(
        task_id="precompute_predictions_mma",
        bash_command=f"{DOCKER_EXEC} python /app/scripts/precompute_predictions_mma.py --days 14",
    )

    generate_recommendations_mma = BashOperator(
        task_id="generate_recommendations_mma",
        bash_command=f"{DOCKER_EXEC} python /app/scripts/generate_recommendations_mma.py --days 14",
    )

    fetch_upcoming_mma >> compute_features_mma >> precompute_predictions_mma >> generate_recommendations_mma

    # ── Horse racing branch (sport_switches.HORSE_RACING_ENABLED) ─
    # Dormant since 2026-11-01: none of the enabled tasks exist and
    # drain_horse_racing settles the recs still pending.
    #
    # Enabled, the pipeline shape per cron tick:
    #   1. upcoming racecards (next 7 days) from The Racing API.
    #      Captures the full bookmaker_odds[] array per runner
    #      (not just the morning_line_odds first-bookmaker decimal)
    #      so the recommendation step can do best-of-N pricing.
    #   2. results for yesterday THROUGH today. Today is essential:
    #      the API serves a race's result minutes after it runs, so
    #      fetching today resolves today's races SAME DAY — they flip
    #      scheduled->finished (same row, via the racing_api_race_id
    #      upsert) and the grader settles their recs, so they show in
    #      the /races "Recent results" tab the same evening instead of
    #      sitting in limbo (run, but not finished) until tomorrow.
    #      Yesterday stays in the window to catch late-posted results.
    #   3. compute_features_horse_racing — race-level + per-entrant.
    #   4. precompute_predictions_horse_racing — market-consensus
    #      baseline (devigged morning lines). Trained ML model
    #      replaces this once enough results data has accumulated.
    #   5. generate_recommendations_horse_racing — value bets via
    #      best-of-N bookmaker pricing vs the consensus probability.
    #      Without step 5 a consensus prediction yields zero EV
    #      against its own morning-line decimal by construction;
    #      the recs step is what unlocks any actionable signal.
    horse_recommendation_tasks = []
    if HORSE_RACING_ENABLED:
        fetch_horse_racing_upcoming = BashOperator(
            task_id="fetch_horse_racing_upcoming",
            bash_command=f"{DOCKER_EXEC} python /app/scripts/load_racing_api.py --upcoming 7",
        )
        fetch_horse_racing_results = BashOperator(
            task_id="fetch_horse_racing_results",
            bash_command=(
                f"{DOCKER_EXEC} python /app/scripts/load_racing_api.py "
                "--results --start $(date -u -d 'yesterday' +%Y-%m-%d) --end $(date -u +%Y-%m-%d)"
            ),
        )
        compute_features_horse_racing = BashOperator(
            task_id="compute_features_horse_racing",
            bash_command=f"{DOCKER_EXEC} python /app/scripts/compute_features_horse_racing.py --days 7",
        )
        precompute_predictions_horse_racing = BashOperator(
            task_id="precompute_predictions_horse_racing",
            bash_command=f"{DOCKER_EXEC} python /app/scripts/precompute_predictions_horse_racing.py --days 7",
        )
        # LambdaMART ranker — beats the consensus baseline by +2.2pts
        # top-1 on the held-out test (memory: horse-racing-ml-ranker-v1).
        # Writes alongside the consensus into race_predictions under a
        # distinct model_name so the recs engine can prefer the ranker
        # when present and fall back to consensus when not. Runs AFTER
        # precompute_predictions_horse_racing so the ranker has access
        # to consensus_prob as an input feature (it's the top-importance
        # feature by a wide margin).
        precompute_predictions_horse_racing_ranker = BashOperator(
            task_id="precompute_predictions_horse_racing_ranker",
            bash_command=(
                f"{DOCKER_EXEC} python " "/app/scripts/precompute_predictions_horse_racing_ranker.py --days 7"
            ),
        )
        generate_recommendations_horse_racing = BashOperator(
            task_id="generate_recommendations_horse_racing",
            bash_command=f"{DOCKER_EXEC} python /app/scripts/generate_recommendations_horse_racing.py --days 2",
        )
        (
            fetch_horse_racing_upcoming
            >> fetch_horse_racing_results
            >> compute_features_horse_racing
            >> precompute_predictions_horse_racing
            >> precompute_predictions_horse_racing_ranker
            >> generate_recommendations_horse_racing
        )

        # Parallel grader for the horse-racing schema (races,
        # race_entrants, race_predictions, race_recommendations). Same
        # split-from-the-pipeline rationale as grade_completed_matches:
        # operates on finished races independently of the upcoming-race
        # branch, so it can run alongside without ordering constraints.
        # Per-race semantics:
        #   - race_predictions: actual_outcome=1/0 per entrant (won vs
        #     lost), is_correct=TRUE iff the consensus favourite won
        #     (applied uniformly to every row in the race).
        #   - race_recommendations: status=won/lost/void with
        #     profit_loss = stake × (odds − 1) on won, −stake on lost,
        #     0 on void.
        grade_completed_races = BashOperator(
            task_id="grade_completed_races",
            bash_command=f"{DOCKER_EXEC} python /app/scripts/grade_completed_races.py --days 14",
        )
        horse_recommendation_tasks = [generate_recommendations_horse_racing]
    else:
        # Dormant: ONE task. `load_racing_api.py --drain` asks
        # /results/{race_id} for each race that carries a pending rec,
        # has been off 10 min and is at most DRAIN_DAYS (3) old, and
        # ingests the result; the grader then settles the recs. No
        # racecards, features, predictions or recs. Nothing pending → no
        # API call (the task is then two cheap queries). Both steps run
        # even when the first fails and the task fails if either did,
        # so an API or credential failure pages instead of leaving recs
        # unsettled. No digest edge: it writes no recs and no alerts.
        drain_horse_racing = BashOperator(
            task_id="drain_horse_racing",
            bash_command=(
                f"rc=0; {DOCKER_EXEC} python /app/scripts/load_racing_api.py --drain || rc=1; "
                f"{DOCKER_EXEC} python /app/scripts/grade_completed_races.py --days 14 || rc=1; exit $rc"
            ),
        )

    # ── Phase 5: grade finished matches ───────────────────────────
    # Walks matches whose status flipped to 'finished' in the last
    # 14 days, computes actual_outcome per market, and:
    #   - updates predictions.actual_outcome / is_correct
    #   - settles betting_recommendations (status, profit_loss, settled_at)
    # Idempotent: WHERE EXISTS guards skip matches already fully graded.
    # Runs every 15 min so accuracy stats stay fresh as games complete.
    #
    # No dependency on the predict/rec tasks above — they're for
    # UPCOMING matches; grading is for FINISHED matches. The two
    # don't intersect, so this can run in parallel with the rest of
    # the pipeline.
    # Results ingestion (audit doc §2.1) — the missing half of the
    # feedback loop. Flips matches scheduled->finished with final scores
    # via the same ESPN endpoints + identity the fixtures path uses, so
    # the grader below settles predictions + recommendations within one
    # pipeline tick of a game ending. One task, all sports chained, to
    # keep the every-15-min task count flat (six separate tasks would
    # add ~576 task-runs/day for no isolation benefit — a partial
    # failure surfaces the same either way via the non-zero exit).
    #
    # Every sport runs even when an earlier one fails, and the task exits
    # non-zero at the end if any did (2026-10-29: the sports used to be
    # chained with &&, so one bad ESPN NBA response skipped NFL/tennis/MMA
    # results too). fetch_upcoming itself now retries a bad response; it
    # exits 1 when EVERY request for a sport failed (an outage) and 3 when it
    # refused a result or status write or met a team-identity problem (see
    # the sport-branch comment above).
    fetch_results = BashOperator(
        task_id="fetch_results",
        bash_command="rc=0; "
        + " ".join(
            f"{DOCKER_EXEC} python /app/scripts/fetch_upcoming.py --sport {s} --results --days-back 3 || rc=1;"
            for s in ("soccer", "nhl", "nba", "nfl", "tennis", "mma")
        )
        + " exit $rc",
    )

    # ALL_DONE: grade whatever results did arrive. Grading only touches
    # finished matches, so a partial results run is safe to grade, and an
    # upstream failure must not also stop settlement for every other sport.
    grade_completed_matches = BashOperator(
        task_id="grade_completed_matches",
        bash_command=f"{DOCKER_EXEC} python /app/scripts/grade_completed_matches.py --days 14",
        trigger_rule=TriggerRule.ALL_DONE,
    )

    # Grade immediately after results land — same tick settlement.
    fetch_results >> grade_completed_matches

    # NHL live-season stats enrichment (audit 2026-10-25). The NHL feature
    # builder rolls team shots / special teams / save% from nhl_match_stats,
    # starting-goalie form from nhl_match_stats.starting_goalie_id and 5v5
    # Corsi/xG from nhl_match_advanced_stats — but only the historical
    # loaders ever wrote those tables, so the 2026-27 season had ZERO rows
    # and every live feature rolled from last season's games. This attaches
    # the NHL API's stats to the ESPN-created fixtures as games finish
    # (--attach-only: never mints a second fixture), then fills the starter
    # and 5v5 rows for the current season. Each step only touches games that
    # still lack data, so a quiet tick is a few cheap requests. Parallel to
    # grading: grading reads scores, not these tables.
    enrich_nhl_stats = BashOperator(
        task_id="enrich_nhl_stats",
        bash_command=" && ".join(
            [
                f"{DOCKER_EXEC} python /app/scripts/load_nhl_historical.py --recent-days 3 --attach-only",
                f"{DOCKER_EXEC} python /app/scripts/backfill_nhl_goalies.py --season current",
                f"{DOCKER_EXEC} python /app/scripts/backfill_nhl_5v5_stats.py --season current",
            ]
        ),
        # Same reasoning as grading: it reads finished NHL games only.
        trigger_rule=TriggerRule.ALL_DONE,
    )
    fetch_results >> enrich_nhl_stats

    # ── Combined digest (fan-in) ──────────────────────────────────
    # Drains the shared Redis queue both branches push into and sends
    # ONE Telegram message with every sport's picks. Runs after both
    # branches' recommendations steps (so value-bet alerts from both
    # sports land in the same digest as the raw prediction alerts).
    #
    # trigger_rule=ALL_DONE so the digest runs whether or not a branch
    # failed. NONE_FAILED_MIN_ONE_SUCCESS (what we tried first) skips
    # the digest entirely when one branch errors, which silently drops
    # the OTHER branch's queued picks — exactly the regression we were
    # trying to avoid. Empty queue → no-op (the helper handles that).
    send_pipeline_digest = BashOperator(
        task_id="send_pipeline_digest",
        bash_command=f"{DOCKER_EXEC} python /app/scripts/send_pipeline_digest.py",
        trigger_rule=TriggerRule.ALL_DONE,
    )

    [
        generate_recommendations,
        generate_recommendations_nhl,
        generate_recommendations_nba,
        generate_recommendations_nfl,
        generate_recommendations_tennis,
        generate_recommendations_mma,
        *horse_recommendation_tasks,
    ] >> send_pipeline_digest

    # Model monitoring (drift metrics) used to be this DAG's terminal task,
    # recomputing a 30-day window every 15 min. It was extracted to its own
    # hourly DAG (dags/monitor_models_dag.py, audit doc §6.2 cadence split) —
    # it only reads graded predictions, so it never needed to run inline here.
