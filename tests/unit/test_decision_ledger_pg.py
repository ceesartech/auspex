"""Real-Postgres integration tests for migration 028 (`bet_decisions`),
`scripts/decision_ledger.py`, and the `/api/v1/decisions/*` FastAPI routes.

Uses Auspex's standard throwaway Postgres cluster pattern built from
`services/data-ingestion/db/migrations/*.sql`. Skipped where no Postgres server
binaries (`initdb`, `pg_ctl`) are on PATH.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest

psycopg2 = pytest.importorskip("psycopg2")
from psycopg2.extras import RealDictCursor  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO / "scripts"
API_SRC_DIR = REPO / "services" / "api" / "src"
MIGRATIONS = REPO / "services" / "data-ingestion" / "db" / "migrations"

pytestmark = pytest.mark.skipif(
    not (shutil.which("initdb") and shutil.which("pg_ctl")),
    reason="no Postgres server binaries on PATH",
)

for p in (str(SCRIPTS_DIR), str(API_SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import decision_ledger  # noqa: E402


@pytest.fixture(scope="module")
def cluster(tmp_path_factory):
    base = tmp_path_factory.mktemp("pg_dec")
    data = base / "data"
    sock = Path(tempfile.mkdtemp(prefix="pgd", dir="/tmp"))
    try:
        subprocess.run(["initdb", "-D", str(data), "-U", "postgres", "-A", "trust"], check=True, capture_output=True)
        subprocess.run(
            ["pg_ctl", "-D", str(data), "-w", "-l", str(base / "log"), "-o", f"-k {sock} -c listen_addresses=''"]
            + ["start"],
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as exc:
        shutil.rmtree(sock, ignore_errors=True)
        pytest.skip(f"cannot start a throwaway Postgres: {exc.stderr.decode(errors='replace')[-300:]}")
    try:
        admin = psycopg2.connect(host=str(sock), user="postgres", dbname="postgres")
        admin.autocommit = True
        admin.cursor().execute("CREATE DATABASE tpl_dec")
        conn = psycopg2.connect(host=str(sock), user="postgres", dbname="tpl_dec")
        conn.autocommit = True
        for f in sorted(MIGRATIONS.glob("*.sql")):
            conn.cursor().execute(f.read_text())
        conn.close()
        yield {"host": str(sock), "admin": admin}
        admin.close()
    finally:
        subprocess.run(["pg_ctl", "-D", str(data), "-m", "immediate", "stop"], capture_output=True)
        shutil.rmtree(sock, ignore_errors=True)


@pytest.fixture
def dsn(cluster):
    name = f"d{uuid.uuid4().hex[:12]}"
    cluster["admin"].cursor().execute(f"CREATE DATABASE {name} TEMPLATE tpl_dec")
    yield {"host": cluster["host"], "user": "postgres", "dbname": name}
    cluster["admin"].cursor().execute(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
def conn(dsn):
    c = psycopg2.connect(**dsn)
    yield c
    c.rollback()
    c.close()


@pytest.fixture
def sa_session(dsn):
    url = f"postgresql+psycopg2://postgres@/{dsn['dbname']}?host={dsn['host']}"
    engine = create_engine(url)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def test_migration_029_serving_and_retention_indexes_exist(conn):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT indexname
            FROM pg_indexes
            WHERE indexname IN (
                'idx_predictions_match_type_created',
                'idx_odds_best_price_lookup',
                'idx_bet_decisions_pass_evaluated_at'
            )
            ORDER BY indexname
            """
        )
        assert [r[0] for r in cur.fetchall()] == [
            "idx_bet_decisions_pass_evaluated_at",
            "idx_odds_best_price_lookup",
            "idx_predictions_match_type_created",
        ]


def test_migration_028_schema_and_no_fks_to_matches_or_teams(conn):
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(
            """
            SELECT c.conname, c.confrelid::regclass::text AS ref_tbl
            FROM pg_constraint c
            WHERE c.contype = 'f'
              AND c.conrelid = 'bet_decisions'::regclass
            """
        )
        assert cur.fetchall() == []

        cur.execute(
            """
            SELECT indexname FROM pg_indexes
            WHERE tablename = 'bet_decisions'
            ORDER BY indexname
            """
        )
        idx_names = {r["indexname"] for r in cur.fetchall()}
        assert {
            "idx_bet_decisions_evaluated_at",
            "idx_bet_decisions_sport_market_decision",
            "idx_bet_decisions_match_id",
            "idx_bet_decisions_reject_reason",
        } <= idx_names


def test_batch_record_decision_persists_bet_and_pass_rows(conn):
    match_id = str(uuid.uuid4())
    pred_id = str(uuid.uuid4())
    race_id = str(uuid.uuid4())

    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        assert decision_ledger.record_decision(
            cur,
            source="batch_generator",
            sport="soccer",
            bet_type="1x2",
            selection="home",
            decision="bet",
            match_id=match_id,
            prediction_id=pred_id,
            bookmaker="pinnacle",
            model_prob=0.53,
            market_consensus_prob=0.47,
            odds_decimal=2.20,
            odds_age_hours=1.25,
            expected_value=0.166,
            kelly_fraction=0.025,
            recommended_stake=25.0,
            bankroll_snapshot=1000.0,
        )
        assert decision_ledger.record_decision(
            cur,
            source="batch_generator",
            sport="horse_racing",
            bet_type="win",
            selection="Sea Biscuit",
            decision="pass",
            match_id=None,
            prediction_id=None,
            bookmaker="betfair",
            model_prob=0.14,
            odds_decimal=15.0,
            odds_age_hours=0.8,
            expected_value=1.10,
            reject_reason="odds_above_max",
            bankroll_snapshot=1000.0,
            context={"race_id": race_id, "runner_count": 10},
        )
    conn.commit()

    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SELECT * FROM bet_decisions ORDER BY evaluated_at ASC, sport DESC")
        rows = cur.fetchall()

    assert len(rows) == 2
    by_sport = {r["sport"]: r for r in rows}
    soccer = by_sport["soccer"]
    assert soccer["decision"] == "bet"
    assert str(soccer["match_id"]) == match_id
    assert soccer["edge_gap"] == pytest.approx(0.06, abs=1e-6)
    assert soccer["policy_version"] == decision_ledger.policy_version()
    assert soccer["gate_snapshot"]["max_odds"] == 5.0

    hr = by_sport["horse_racing"]
    assert hr["decision"] == "pass"
    assert hr["reject_reason"] == "odds_above_max"
    assert hr["context"]["race_id"] == race_id
    assert hr["recommended_stake"] == 0.0


def test_decision_check_constraint_enforced_by_postgres(conn):
    with conn.cursor() as cur:
        with pytest.raises(psycopg2.errors.CheckViolation):
            cur.execute(
                """
                INSERT INTO bet_decisions (source, sport, bet_type, selection, decision, policy_version)
                VALUES ('api_evaluate', 'soccer', '1x2', 'home', 'invalid_choice', 'deadbeef1234')
                """
            )
    conn.rollback()


@pytest.mark.asyncio
async def test_api_decisions_routes_end_to_end_against_real_postgres(conn, sa_session):
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO user_preferences (preference_key, preference_value)
            VALUES ('bankroll', '{"value": 2500}'::jsonb)
            ON CONFLICT (preference_key) DO UPDATE SET preference_value = EXCLUDED.preference_value
            """
        )
    conn.commit()

    with patch("config.settings") as mock_settings:
        mock_settings.JWT_SECRET = "test-secret"
        mock_settings.JWT_ALGORITHM = "HS256"
        mock_settings.JWT_EXPIRATION_HOURS = 24
        mock_settings.DATABASE_URL = "postgresql://postgres@localhost/test"
        mock_settings.REDIS_URL = "redis://localhost:6379/15"

        from routes.decisions import (
            CandidatePayload,
            EvaluateRequest,
            PortfolioRequest,
            evaluate_bet_portfolio,
            evaluate_single_bet,
            get_gates,
            list_decision_ledger,
        )

        # 1. Evaluate and persist a single clean soccer bet using live user_preferences bankroll.
        eval_resp = await evaluate_single_bet(
            EvaluateRequest(
                candidate=CandidatePayload(
                    sport="soccer",
                    bet_type="1x2",
                    selection="home",
                    odds_decimal=2.20,
                    model_prob=0.52,
                    market_consensus_prob=0.47,
                    odds_age_hours=1.0,
                    match_id=str(uuid.uuid4()),
                    bookmaker="pinnacle",
                ),
                record=True,
            ),
            db=sa_session,
            user={"user_id": "owner"},
        )
        assert eval_resp["decision"] == "bet"
        assert eval_resp["bankroll"] == 2500.0
        assert eval_resp["decision_id"] is not None

        # 2. Portfolio evaluation persisting both accepted and rejected (duplicate match + disabled MMA) rows.
        shared_match = str(uuid.uuid4())
        port_resp = await evaluate_bet_portfolio(
            PortfolioRequest(
                candidates=[
                    CandidatePayload(
                        sport="soccer",
                        bet_type="1x2",
                        selection="home",
                        odds_decimal=2.25,
                        model_prob=0.52,
                        market_consensus_prob=0.46,
                        odds_age_hours=1.0,
                        match_id=shared_match,
                    ),
                    CandidatePayload(
                        sport="soccer",
                        bet_type="asian_handicap",
                        selection="home_-0.5",
                        odds_decimal=2.15,
                        model_prob=0.52,
                        market_consensus_prob=0.46,
                        odds_age_hours=1.0,
                        match_id=shared_match,
                    ),
                    CandidatePayload(
                        sport="mma",
                        bet_type="moneyline",
                        selection="fighter_a",
                        odds_decimal=2.10,
                        model_prob=0.60,
                        market_consensus_prob=0.52,
                        odds_age_hours=1.0,
                    ),
                ],
                record=True,
            ),
            db=sa_session,
            user={"user_id": "owner"},
        )
        assert len(port_resp["accepted"]) == 1
        assert len(port_resp["rejected"]) == 2
        assert len(port_resp["recorded_decision_ids"]) == 3

        # 3. Gates introspection returns live recent counts from real bet_decisions rows.
        gates_resp = await get_gates(
            sport=None,
            include_recent_counts=True,
            days=7,
            db=sa_session,
            user={"user_id": "owner"},
        )
        counts_by_reason = {item["reason"]: item["count"] for item in gates_resp["recent_ledger_summary"]}
        assert counts_by_reason["accepted"] == 2
        assert counts_by_reason["duplicate_match_exposure"] == 1
        assert counts_by_reason["stream_disabled:mma:moneyline"] == 1

        # 4. Ledger endpoint filters cleanly on sport and decision.
        ledger_pass = await list_decision_ledger(
            sport="soccer",
            bet_type=None,
            decision="pass",
            reject_reason="duplicate_match_exposure",
            limit=50,
            db=sa_session,
            user={"user_id": "owner"},
        )
        assert ledger_pass["count"] == 1
        assert ledger_pass["items"][0]["reject_reason"] == "duplicate_match_exposure"


def test_all_seven_generators_wire_decision_ledger():
    expected = [
        "generate_recommendations.py",
        "generate_recommendations_nba.py",
        "generate_recommendations_nfl.py",
        "generate_recommendations_nhl.py",
        "generate_recommendations_mma.py",
        "generate_recommendations_tennis.py",
        "generate_recommendations_horse_racing.py",
    ]
    for name in expected:
        text = (SCRIPTS_DIR / name).read_text()
        assert "import decision_ledger" in text, f"{name} missing decision_ledger import"
        assert "decision_ledger.record_decision(" in text, f"{name} missing record_decision call"
