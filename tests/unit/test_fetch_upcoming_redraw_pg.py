"""A re-drawn MMA slot is not for good: fetch_upcoming against a real Postgres
(a throwaway cluster built from services/data-ingestion/db/migrations, one
database per test from a template), through the real handlers (process_event,
record_results, cancel_dropped_bouts, backfill_results.run).

UFC 2026-11-07: ESPN swapped Austin Bashi's opponent under competition
401928114, listed the original pairing again, then listed the new one (Bashi v
Calderon) under 401933235. Both rows ended 'cancelled' as re-drawn slots, the
new id was stamped onto a cancelled row, and on fight night the result was
refused with a WARNING: a fought bout sat cancelled for 21 days.

  * the churn, replayed end to end: the bout that was fought ends 'finished'
    with its result and its pre-fight prediction graded, the one that was not
    ends 'cancelled' with ESPN's dropped-from-card proof, and no third row
    appears; the state prod was left in is repaired by one results sweep, and
    by backfill_results (the re-opened result and the stamped rows plan as
    `other`, the re-opened row is graded);
  * a re-draw release ESPN lists again at its slot is re-opened, on either
    path, also when the row first has to be moved to ESPN's kickoff — and is
    NOT when another row holds the slot the result is written to (a reversed
    fork, a time fork), nor when the cancel is someone else's (an operator's,
    a duplicate's, another status_source);
  * the row read of the re-open locks the row against every other writer of
    it until the sweep commits, and not against a child-row insert: the
    fixtures sweep and the odds job do not wait on each other, nor do the
    results sweep and the odds job;
  * a finished card stamps the releases it does not list, once, with the
    release's marker kept; not a future-dated one, not one the card lists, not
    from a card with an unparseable competition or an unresolved side (which
    cancels nothing either);
  * a result refused on a cancelled row is counted for MMA (exit 3).

Skipped where no Postgres server binaries are on PATH (initdb, pg_ctl).
"""

from __future__ import annotations

import importlib.util
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import uuid
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

psycopg2 = pytest.importorskip("psycopg2")
from psycopg2.extras import RealDictCursor  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO / "scripts"
MIGRATIONS = REPO / "services" / "data-ingestion" / "db" / "migrations"

pytestmark = pytest.mark.skipif(
    not (shutil.which("initdb") and shutil.which("pg_ctl")), reason="no Postgres server binaries on PATH"
)

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fu = _load("fetch_upcoming", "fetch_upcoming.py")
gcm = _load("grade_completed_matches", "grade_completed_matches.py")
bf = _load("backfill_results_redraw_pg", "backfill_results.py")  # binds the fetch_upcoming loaded above
flo = _load("fetch_live_odds_redraw_pg", "fetch_live_odds.py")  # the odds job's own inserts, for the row-lock tests

MMA = fu.SPORT_CONFIGS["mma"]
NOW = datetime.now(timezone.utc).replace(second=0, microsecond=0)  # ESPN's dates carry minutes, not seconds
CARD = NOW - timedelta(days=10)  # the card's prelims; its main card starts 3 h later
MAIN = CARD + timedelta(hours=3)
EVENT = "600061268"
X, Y = "401928114", "401933235"  # the competition id ESPN re-drew, and the one it gave the new pairing
DROP_PROOF = {"espn_status": fu.DROPPED_FROM_CARD, "status_source": "espn_scoreboard", "dropped_from_event": EVENT}
REDRAWN = {"season_type": "regular", "redrawn_espn_id": X}


@pytest.fixture(scope="module")
def cluster(tmp_path_factory):
    base = tmp_path_factory.mktemp("pg")
    data = base / "data"
    sock = Path(tempfile.mkdtemp(prefix="pgr", dir="/tmp"))  # a Unix socket path is limited to ~100 bytes
    try:
        subprocess.run(["initdb", "-D", str(data), "-U", "postgres", "-A", "trust"], check=True, capture_output=True)
        subprocess.run(
            ["pg_ctl", "-D", str(data), "-w", "-l", str(base / "log"), "-o", f"-k {sock} -c listen_addresses=''"]
            + ["start"],
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as exc:  # an environment that cannot host a cluster (root, no shm)
        shutil.rmtree(sock, ignore_errors=True)
        pytest.skip(f"cannot start a throwaway Postgres: {exc.stderr.decode(errors='replace')[-300:]}")
    try:
        admin = psycopg2.connect(host=str(sock), user="postgres", dbname="postgres")
        admin.autocommit = True
        admin.cursor().execute("CREATE DATABASE tpl")
        conn = psycopg2.connect(host=str(sock), user="postgres", dbname="tpl")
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
    name = f"t{uuid.uuid4().hex[:12]}"
    cluster["admin"].cursor().execute(f"CREATE DATABASE {name} TEMPLATE tpl")
    yield {"host": cluster["host"], "user": "postgres", "dbname": name}
    cluster["admin"].cursor().execute(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
def cur(dsn):
    conn = psycopg2.connect(**dsn)
    with conn.cursor(cursor_factory=RealDictCursor) as c:
        yield c
    conn.rollback()
    conn.close()


@pytest.fixture(autouse=True)
def espn(monkeypatch):
    """Every counter at 0, and ESPN's core API stubbed: asked only about the competitions a test names."""
    answers: dict = {}

    def core(cfg, slug, event_id, comp_id):
        assert str(comp_id) in answers, f"unexpected core API call for competition {comp_id}"
        return answers[str(comp_id)], True

    monkeypatch.setattr(fu, "espn_core_result", core)
    for key in list(fu.IDENTITY_STATS):
        monkeypatch.setitem(fu.IDENTITY_STATS, key, 0)
    return answers


def _counted() -> dict:
    return {k: v for k, v in fu.IDENTITY_STATS.items() if v}


# ── rows ──────────────────────────────────────────────────────────────


def _league(cur) -> str:
    return str(fu.ensure_league(cur, MMA, "UFC", "UFC", "USA"))


def _fighter(cur, name: str, espn: str | None = None) -> str:
    cur.execute(
        "INSERT INTO teams (name, normalized_name, sport, external_ids) VALUES (%s, %s, 'mma', %s::jsonb) "
        "RETURNING id::text AS id",
        (name, fu.normalize_team(name), json.dumps({"espn": espn} if espn else {})),
    )
    return cur.fetchone()["id"]


def _row(cur, league, home, away, kickoff, espn=None, status="scheduled", metadata=None, scores=(None, None)):
    cur.execute(
        """
        INSERT INTO matches (league_id, home_team_id, away_team_id, match_date, status, season, external_ids,
                             metadata, home_score, away_score)
        VALUES (%s, %s, %s, %s, %s, '2026', %s::jsonb, %s::jsonb, %s, %s) RETURNING id::text AS id
        """,
        (league, home, away, kickoff, status, json.dumps({"espn": espn} if espn else {}), json.dumps(metadata or {}))
        + tuple(scores),
    )
    return cur.fetchone()["id"]


def _prediction(cur, match_id, pick="home", created_at=None) -> str:
    cur.execute(
        """
        INSERT INTO predictions (match_id, model_name, model_version, prediction_type, predicted_outcome,
                                 confidence, probabilities, created_at)
        VALUES (%s, 'ensemble_mma_ml', 'v1', 'moneyline', %s, 0.6, '{"home": 0.6, "away": 0.4}'::jsonb, %s)
        RETURNING id::text AS id
        """,
        (match_id, pick, created_at or CARD - timedelta(days=3)),
    )
    return cur.fetchone()["id"]


def _rec(cur, match_id, prediction_id, status="pending", created_at=None) -> str:
    cur.execute(
        """
        INSERT INTO betting_recommendations (prediction_id, match_id, bet_type, selection, odds_at_recommendation,
                                             bookmaker, recommended_stake, status, created_at)
        VALUES (%s, %s, 'moneyline', 'home', 3.0000, 'b', 10.00, %s, %s) RETURNING id::text AS id
        """,
        (prediction_id, match_id, status, created_at or CARD - timedelta(days=2)),
    )
    return cur.fetchone()["id"]


def _get(cur, table, row_id, *cols):
    cur.execute(f"SELECT {', '.join(cols)} FROM {table} WHERE id = %s", (row_id,))
    return dict(cur.fetchone())


MATCH_COLS = ("status", "home_score", "away_score", "external_ids", "metadata", "match_date")


def _match(cur, match_id) -> dict:
    return _get(cur, "matches", match_id, *MATCH_COLS)


def _tuple_version(cur, match_id) -> str:
    """The row version's physical address: any UPDATE of the row changes it, also one that changes no value."""
    cur.execute("SELECT ctid::text AS v FROM matches WHERE id = %s", (match_id,))
    return cur.fetchone()["v"]


def _id_of(cur, home: str, away: str) -> str:
    """The one row of the ordered pair (by fighter name)."""
    cur.execute(
        """
        SELECT m.id::text AS id
          FROM matches m
          JOIN teams th ON th.id = m.home_team_id
          JOIN teams ta ON ta.id = m.away_team_id
         WHERE th.name = %s AND ta.name = %s
        """,
        (home, away),
    )
    rows = cur.fetchall()
    assert len(rows) == 1, f"{len(rows)} rows for {home} v {away}"
    return rows[0]["id"]


def _count_matches(cur) -> int:
    cur.execute("SELECT count(*) AS n FROM matches")
    return cur.fetchone()["n"]


# ── ESPN payloads ─────────────────────────────────────────────────────


def _side(who, won):
    """A UFC competitor: the athlete id sits on the competitor itself, when ESPN gives one."""
    name, athlete = who if isinstance(who, tuple) else (who, None)
    side = {"athlete": {"displayName": name}, "winner": won}
    if athlete:
        side["id"] = athlete
    return side


def _comp(comp_id, when, home, away, winner="home", state="post", name="STATUS_FINAL"):
    return {
        "id": comp_id,
        "date": when.strftime("%Y-%m-%dT%H:%MZ"),
        "status": {
            "period": 3,
            "displayClock": "5:00",
            "type": {"state": state, "completed": name == "STATUS_FINAL", "name": name, "detail": "Final"},
        },
        "competitors": [_side(home, winner == "home"), _side(away, winner == "away")],
    }


def _pre(comp_id, when, home, away):
    return _comp(comp_id, when, home, away, winner=None, state="pre", name="STATUS_SCHEDULED")


def _card(event_id, *comps):
    return {"id": event_id, "season": {"type": 2}, "competitions": list(comps)}


def _list(cur, league, *comps, event_id=EVENT) -> int:
    """One fixtures sweep that finds these competitions on the card, as fetch_all runs it."""
    events = [_card(event_id, *comps)]
    pair_index = fu.build_pair_index(MMA, events)
    return sum(fu.process_event(cur, MMA, league, ev, pair_index=pair_index, league_slug="ufc") for ev in events)


def _results(cur, league, *comps, event_id=EVENT) -> int:
    """One results sweep over the card, as fetch_results_all and backfill_results run it."""
    return fu.record_results(cur, MMA, league, [_card(event_id, *comps)], "ufc")


def _errors(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


class _WriterInBetween:
    """The sweep's cursor, with another writer let in just before one statement runs: the row changes between the
    sweep's read of it and its guarded write. Every other call goes straight to the real cursor."""

    def __init__(self, cur, before_statement: str, change):
        self._cur, self._before, self._change = cur, before_statement, change
        self.let_in = 0

    def execute(self, sql, params=None):
        if sql == self._before:
            self.let_in += 1
            self._change(self._cur)
        return self._cur.execute(sql, params)

    def __getattr__(self, name):
        return getattr(self._cur, name)


# A league that is not the UFC, with a row at the card's kickoff: another sport's, and a second one of the sport.
OTHER_LEAGUES = [
    pytest.param("tennis", fu.SPORT_CONFIGS["tennis"].leagues["atp"], id="tennis"),
    pytest.param("mma", ("PFL", "PFL", "USA"), id="another MMA league"),
]


def _other_league_row(cur, sport: str, league_args: tuple, status: str, metadata: dict, espn=None) -> str:
    league = str(fu.ensure_league(cur, fu.SPORT_CONFIGS[sport], *league_args))
    sides = []
    for name in ("Fritz", "Tsitsipas"):
        cur.execute(
            "INSERT INTO teams (name, normalized_name, sport) VALUES (%s, %s, %s) RETURNING id::text AS id",
            (name, fu.normalize_team(name), sport),
        )
        sides.append(cur.fetchone()["id"])
    return _row(cur, league, sides[0], sides[1], CARD, espn, status, metadata)


# The three fighters of the incident (ESPN athlete ids as the 2026-11-07 scoreboard carries them; Brennan was not
# on it, his id here is made up) and one bout that stays on the card throughout.
BRENNAN, BASHI, CALDERON = ("Lucas Brennan", "4400001"), ("Austin Bashi", "5120304"), ("Carlos Calderon", "5125484")
SUAREZ, JANDIROBA = ("Tatiana Suarez", "4020435"), ("Virna Jandiroba", "4289516")
MAIN_EVENT = "401928111"


# ── the churn, end to end ─────────────────────────────────────────────


class TestTheChurnOfNovember7:
    """P = Brennan v Bashi under X; X lists Q = Bashi v Calderon; X lists P again; P leaves the card and Q is listed
    under a new id Y; the card finishes with Q fought."""

    def _until_fight_night(self, cur):
        league = _league(cur)
        headliner = _pre(MAIN_EVENT, MAIN, SUAREZ, JANDIROBA)
        assert _list(cur, league, _pre(X, CARD, BRENNAN, BASHI), headliner) == 2
        p = _id_of(cur, "Lucas Brennan", "Austin Bashi")
        # X lists Q: the slot was re-drawn. P is released (cancelled, the id off it), Q gets its own row.
        _list(cur, league, _pre(X, CARD, BASHI, CALDERON), headliner)
        q = _id_of(cur, "Austin Bashi", "Carlos Calderon")
        released = _match(cur, p)
        assert (released["status"], released["external_ids"], released["metadata"]) == ("cancelled", {}, REDRAWN)
        assert (_match(cur, q)["status"], _match(cur, q)["external_ids"]) == ("scheduled", {"espn": X})
        prediction = _prediction(cur, q, pick="home")  # the pre-fight prediction, on the bout that will be fought
        # X lists P again: Q is released, and P — a release ESPN lists again at its slot — is re-opened.
        _list(cur, league, _pre(X, CARD, BRENNAN, BASHI), headliner)
        reopened = {"season_type": "regular", fu.REOPENED_KEY: X}
        back = _match(cur, p)
        assert (back["status"], back["external_ids"], back["metadata"]) == ("scheduled", {"espn": X}, reopened)
        swapped_out = _match(cur, q)
        assert (swapped_out["status"], swapped_out["external_ids"], swapped_out["metadata"]) == (
            "cancelled",
            {},
            REDRAWN,
        )
        # P leaves the card; Q is listed under a new id Y. Q is a release ESPN lists again: re-opened, Y on it.
        _list(cur, league, _pre(Y, CARD, BASHI, CALDERON), headliner)
        relisted = _match(cur, q)
        assert (relisted["status"], relisted["external_ids"], relisted["metadata"]) == (
            "scheduled",
            {"espn": Y},
            reopened,
        )
        assert _match(cur, p) == back  # P: not listed, not touched
        return league, p, q, prediction, reopened

    FINALS = (_comp(Y, CARD, BASHI, CALDERON, winner="home"), _comp(MAIN_EVENT, MAIN, SUAREZ, JANDIROBA, winner="away"))

    def test_the_fought_bout_is_finished_and_graded_and_the_other_is_proven_dropped(self, cur, caplog):
        league, p, q, prediction, reopened = self._until_fight_night(cur)
        assert _results(cur, league, *self.FINALS) == 2
        assert _errors(caplog) == []  # every step of the churn is ordinary: nothing refused, nothing missed
        fought = _match(cur, q)
        assert (fought["status"], fought["home_score"], fought["away_score"]) == ("finished", 1, 0)
        assert fought["external_ids"] == {"espn": Y}
        assert fought["metadata"] == {**reopened, "result_detail": "FINAL", "result_source": "espn_scoreboard"}
        # The outcome trigger graded the pre-fight prediction on the flip.
        assert _get(cur, "predictions", prediction, "actual_outcome", "is_correct") == {
            "actual_outcome": "home",
            "is_correct": True,
        }
        # P was 'scheduled' under an id the finished card does not list: cancelled with ESPN's proof, correctable.
        dropped = _match(cur, p)
        assert (dropped["status"], dropped["external_ids"]) == ("cancelled", {})
        assert dropped["metadata"] == {**reopened, **DROP_PROOF, "cancelled_espn_id": X}
        assert fu.espn_cancelled(dropped["status"], dropped["metadata"])
        # No third row: the two pairings and the headliner.
        assert _count_matches(cur) == 3
        assert _counted() == {}

    def test_the_next_sweeps_change_nothing(self, cur):
        league, p, q, _, _ = self._until_fight_night(cur)
        _results(cur, league, *self.FINALS)
        before = {m: (_match(cur, m), _tuple_version(cur, m)) for m in (p, q)}
        assert _results(cur, league, *self.FINALS) == 2  # the 15-minute sweep rewrites the card for 3 days
        assert _match(cur, p) == before[p][0] and _match(cur, q) == before[q][0]
        assert _tuple_version(cur, p) == before[p][1]  # the dropped row is not written again
        assert _count_matches(cur) == 3 and _counted() == {}

    def test_the_grader_then_finds_nothing_left_to_grade(self, cur):
        league, p, q, prediction, _ = self._until_fight_night(cur)
        _results(cur, league, *self.FINALS)
        assert gcm.list_ungraded_predictions(cur, q) == []


class TestTheStateProdWasLeftIn:
    """What the old code left behind (prod 2026-11-28): Q 'cancelled' as a re-drawn slot while holding the new id
    and the pre-fight prediction, P 'cancelled' as a re-drawn slot still holding X, and a third release with no id
    (Brady v Bonfim, re-drawn out of the main card)."""

    def _world(self, cur, rec_voided=True):
        league = _league(cur)
        f = {name: _fighter(cur, name, athlete) for name, athlete in (BRENNAN, BASHI, CALDERON, SUAREZ, JANDIROBA)}
        f["Sean Brady"], f["Gabriel Bonfim"] = _fighter(cur, "Sean Brady", "4350812"), _fighter(cur, "Gabriel Bonfim")
        ids = {
            "q": _row(cur, league, f["Austin Bashi"], f["Carlos Calderon"], CARD, Y, "cancelled", REDRAWN),
            "p": _row(cur, league, f["Lucas Brennan"], f["Austin Bashi"], CARD, X, "cancelled", REDRAWN),
            "r": _row(
                cur,
                league,
                f["Sean Brady"],
                f["Gabriel Bonfim"],
                MAIN,
                None,
                "cancelled",
                {"season_type": "regular", "redrawn_espn_id": "401911641"},
            ),
            "headliner": _row(cur, league, f["Tatiana Suarez"], f["Virna Jandiroba"], MAIN, MAIN_EVENT),
        }
        ids["prediction"] = _prediction(cur, ids["q"], pick="home")
        ids["rec"] = _rec(cur, ids["q"], ids["prediction"])
        if rec_voided:
            # The grader voided the rec 72 h after the kickoff of the 'cancelled' row, as it did on prod.
            assert gcm.void_recs_on_cancelled_matches(cur) == (1, 0)
        return league, ids

    FINALS = TestTheChurnOfNovember7.FINALS

    def _assert_repaired(self, cur, ids):
        fought = _match(cur, ids["q"])
        assert (fought["status"], fought["home_score"], fought["away_score"]) == ("finished", 1, 0)
        assert fought["external_ids"] == {"espn": Y}
        assert fought["metadata"] == {
            "season_type": "regular",
            fu.REOPENED_KEY: X,
            "result_detail": "FINAL",
            "result_source": "espn_scoreboard",
        }
        assert _get(cur, "predictions", ids["prediction"], "actual_outcome", "is_correct") == {
            "actual_outcome": "home",
            "is_correct": True,
        }
        # A rec the grader already voided stays void: nothing re-opens a settled rec.
        assert _get(cur, "betting_recommendations", ids["rec"], "status", "actual_result", "profit_loss") == {
            "status": "void",
            "actual_result": gcm.CANCELLED_VOID_RESULT,
            "profit_loss": Decimal("0.00"),
        }
        # P never fought: the finished card lists neither its id nor its pairing. Stamped, its id moved off it.
        p = _match(cur, ids["p"])
        assert (p["status"], p["external_ids"]) == ("cancelled", {})
        assert p["metadata"] == {**REDRAWN, **DROP_PROOF, "cancelled_espn_id": X}
        r = _match(cur, ids["r"])
        assert (r["status"], r["external_ids"]) == ("cancelled", {})
        assert r["metadata"] == {"season_type": "regular", "redrawn_espn_id": "401911641", **DROP_PROOF}
        for row in (p, r):  # still final for both upserts; still a release a later listing would re-open
            assert not fu.espn_cancelled(row["status"], row["metadata"])
            assert fu.redraw_release(row["status"], row["metadata"])

    def test_one_results_sweep_of_the_card_repairs_it(self, cur, caplog):
        league, ids = self._world(cur)
        assert _results(cur, league, *self.FINALS) == 2
        self._assert_repaired(cur, ids)
        assert _count_matches(cur) == 4 and _counted() == {}
        # Again: nothing is stamped twice, nothing re-opened, nothing counted, nothing logged at ERROR.
        versions = {k: _tuple_version(cur, ids[k]) for k in ("p", "r")}
        assert _results(cur, league, *self.FINALS) == 2
        assert {k: _tuple_version(cur, ids[k]) for k in ("p", "r")} == versions
        self._assert_repaired(cur, ids)
        assert _counted() == {} and _errors(caplog) == []

    # backfill_results: the re-opened result and both stamps are `other` (a 'cancelled' row changed); the headliner
    # is an ordinary flip. No rec changes: the only rec was voided long ago.
    PLAN = {
        "results": 2,
        "flipped": 1,
        "inserted": 0,
        "cancelled": 0,
        "stamped": 0,
        "rescored": 0,
        "other": 3,
        "recs_settled": 0,
        "recs_voided": 0,
        "recs_other": 0,
        "recs_left": 0,
        "fetch_failed": 0,
        "identity_refused": 0,
    }

    def _backfill(self, dsn, tmp_path, name, **kw):
        conn = psycopg2.connect(**dsn)
        try:
            return bf.run(
                conn,
                "mma",
                [CARD.date()],
                events_by_slug={"ufc": [_card(EVENT, *self.FINALS)]},
                out_csv=tmp_path / f"{name}.csv",
                archive=tmp_path / f"{name}.jsonl.gz",
                **kw,
            )
        finally:
            conn.close()

    def _committed_world(self, dsn, rec_voided=True):
        conn = psycopg2.connect(**dsn)
        with conn.cursor(cursor_factory=RealDictCursor) as c:
            _, ids = self._world(c, rec_voided)
        conn.commit()
        conn.close()
        return ids

    def test_the_backfill_plans_the_repair_as_other_and_grades_the_reopened_row(self, dsn, tmp_path):
        ids = self._committed_world(dsn)
        dry = self._backfill(dsn, tmp_path, "dry")
        assert dry["plan"] == self.PLAN and not dry["plan_mismatch"]
        changes = {e["id"]: e["change"] for e in dry["entries"] if e["kind"] == "match"}
        assert changes == {ids["q"]: "other", ids["p"]: "other", ids["r"]: "other", ids["headliner"]: "flipped"}
        conn = psycopg2.connect(**dsn)
        with conn.cursor(cursor_factory=RealDictCursor) as c:
            assert _match(c, ids["q"])["status"] == "cancelled"  # the dry run rolled back
        conn.close()
        applied = self._backfill(dsn, tmp_path, "apply", apply_changes=True, expect_plan=self.PLAN)
        assert applied["plan"] == self.PLAN and not applied["plan_mismatch"]
        conn = psycopg2.connect(**dsn)
        with conn.cursor(cursor_factory=RealDictCursor) as c:
            self._assert_repaired(c, ids)
        conn.close()
        again = self._backfill(dsn, tmp_path, "again")
        assert {k: again["plan"][k] for k in bf.WRITE_KEYS} == dict.fromkeys(bf.WRITE_KEYS, 0)
        assert again["plan"]["results"] == 2 and again["plan"]["identity_refused"] == 0

    def test_a_pending_rec_on_the_reopened_row_is_settled_on_the_result(self, dsn, tmp_path):
        # Inside 72 h of the kickoff the grader has not voided it yet: it settles honestly on the result.
        ids = self._committed_world(dsn, rec_voided=False)
        plan = {**self.PLAN, "recs_settled": 1}
        applied = self._backfill(dsn, tmp_path, "apply", apply_changes=True, expect_plan=plan)
        assert applied["plan"] == plan and not applied["plan_mismatch"]
        conn = psycopg2.connect(**dsn)
        with conn.cursor(cursor_factory=RealDictCursor) as c:
            rec = _get(c, "betting_recommendations", ids["rec"], "status", "profit_loss")
        conn.close()
        assert rec == {"status": "won", "profit_loss": Decimal("20.00")}


# ── a release ESPN lists again at its slot is re-opened ───────────────


def _release_by_the_sweep(cur, league, comp_id=X, when=CARD):
    """Al v Bo listed under `comp_id`, then Al v Cy under the same id: Al v Bo is a re-draw release, made by the
    sweep itself. Returns (the released row, the row that took the slot)."""
    _list(cur, league, _pre(comp_id, when, "Al", "Bo"))
    _list(cur, league, _pre(comp_id, when, "Al", "Cy"))
    return _id_of(cur, "Al", "Bo"), _id_of(cur, "Al", "Cy")


class TestReopen:
    def test_the_fixtures_path_reopens_it_and_stamps_the_listing_id(self, cur, caplog):
        league = _league(cur)
        released, _ = _release_by_the_sweep(cur, league)
        assert _match(cur, released)["metadata"] == REDRAWN
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert _list(cur, league, _pre("555", CARD, "Al", "Bo")) == 1
        row = _match(cur, released)
        assert (row["status"], row["external_ids"]) == ("scheduled", {"espn": "555"})
        assert row["metadata"] == {"season_type": "regular", fu.REOPENED_KEY: X}
        assert any(f"Re-opened mma row {released}" in r.getMessage() for r in caplog.records)
        assert _counted() == {}

    def test_the_results_path_reopens_it_and_records_the_result(self, cur):
        league = _league(cur)
        released, taker = _release_by_the_sweep(cur, league)
        prediction = _prediction(cur, released, pick="away")
        final = _comp("555", CARD, "Al", "Bo", winner="away")
        assert _results(cur, league, final, _comp(X, CARD, "Al", "Cy")) == 2
        row = _match(cur, released)
        assert (row["status"], row["home_score"], row["away_score"]) == ("finished", 0, 1)
        assert row["external_ids"] == {"espn": "555"} and fu.REOPENED_KEY in row["metadata"]
        assert "redrawn_espn_id" not in row["metadata"]
        assert _get(cur, "predictions", prediction, "is_correct")["is_correct"] is True
        assert _match(cur, taker)["status"] == "finished"
        assert _counted() == {}

    def test_a_release_is_moved_to_espns_kickoff_and_reopened_when_its_id_resolves_it(self, cur):
        # The pre-fix shape: a release still holding an ESPN id, at a kickoff ESPN has since moved.
        league = _league(cur)
        al, bo = _fighter(cur, "Al"), _fighter(cur, "Bo")
        row = _row(cur, league, al, bo, CARD - timedelta(hours=2), Y, "cancelled", REDRAWN)
        assert _results(cur, league, _comp(Y, CARD, "Al", "Bo", winner="home")) == 1
        got = _match(cur, row)
        assert (got["status"], got["home_score"], got["match_date"]) == ("finished", 1, CARD)
        assert _count_matches(cur) == 1 and _counted() == {}

    def test_a_no_winner_result_lands_on_the_reopened_row(self, cur, espn):
        league = _league(cur)
        released, _ = _release_by_the_sweep(cur, league)
        draw = _comp("555", CARD, "Al", "Bo", winner=None)
        for side, cards in zip(draw["competitors"], ([28, 28, 28], [28, 28, 28])):
            side["linescores"] = [{"value": float(sum(cards)), "linescores": [{"value": float(v)} for v in cards]}]
        espn["555"] = "draw"
        assert _results(cur, league, draw, _comp(X, CARD, "Al", "Cy")) == 2
        row = _match(cur, released)
        assert (row["status"], row["home_score"], row["away_score"]) == ("finished", None, None)
        assert row["metadata"]["no_winner"] == "draw" and _counted() == {}

    def test_the_ping_pong_follows_espns_listing(self, cur):
        """Each time ESPN flips the slot, the listed pairing is 'scheduled' and the other a release; no third row
        and no id on two rows."""
        league = _league(cur)
        a_b, a_c = _release_by_the_sweep(cur, league)
        for listed, other, names in ((a_b, a_c, ("Al", "Bo")), (a_c, a_b, ("Al", "Cy")), (a_b, a_c, ("Al", "Bo"))):
            _list(cur, league, _pre(X, CARD, *names))
            on, off = _match(cur, listed), _match(cur, other)
            assert (on["status"], on["external_ids"]) == ("scheduled", {"espn": X})
            assert "redrawn_espn_id" not in on["metadata"]
            assert (off["status"], off["external_ids"]) == ("cancelled", {})
            assert off["metadata"]["redrawn_espn_id"] == X
        assert _count_matches(cur) == 2 and _counted() == {}

    def test_a_reversed_fork_holding_the_slot_takes_the_result_and_the_release_is_not_reopened(self, cur, caplog):
        league = _league(cur)
        al, bo = _fighter(cur, "Al"), _fighter(cur, "Bo")
        release = _row(cur, league, al, bo, CARD, Y, "cancelled", REDRAWN)
        fork = _row(cur, league, bo, al, CARD)
        before, version = _match(cur, release), _tuple_version(cur, release)
        card = _comp(Y, CARD, "Bo", "Al", winner="home")  # ESPN lists it the fork's way round
        assert _results(cur, league, card) == 1
        assert (_match(cur, fork)["status"], _match(cur, fork)["home_score"]) == ("finished", 1)
        assert _match(cur, release) == before and _tuple_version(cur, release) == version
        assert _counted() == {}  # the result was written (on the fork): not a refusal
        # ... and the finished card does not stamp the release as never fought: it is logged as a missed result.
        assert any(f"mma row {release}" in m and "a result missed its row" in m for m in _errors(caplog))
        assert _match(cur, release) == before

    def test_a_time_fork_holding_the_slot_takes_the_result_and_the_release_is_not_reopened(self, cur, caplog):
        league = _league(cur)
        al, bo = _fighter(cur, "Al"), _fighter(cur, "Bo")
        release = _row(cur, league, al, bo, CARD - timedelta(hours=2), Y, "cancelled", REDRAWN)
        fork = _row(cur, league, al, bo, CARD)
        before, version = _match(cur, release), _tuple_version(cur, release)
        assert _results(cur, league, _comp(Y, CARD, "Al", "Bo", winner="away")) == 1
        assert (_match(cur, fork)["status"], _match(cur, fork)["away_score"]) == ("finished", 1)
        assert _match(cur, release) == before and _tuple_version(cur, release) == version
        assert _counted() == {}
        assert any(f"mma row {release}" in m and "a result missed its row" in m for m in _errors(caplog))

    NOT_A_RELEASE = [
        pytest.param({}, id="an operator's cancel"),
        pytest.param({"redrawn_espn_id": X, "orphan_of": "00000000-0000-0000-0000-000000000001"}, id="a duplicate"),
        pytest.param({"redrawn_espn_id": X, "status_source": "operator"}, id="another status_source"),
        pytest.param({"status_source": "espn_scoreboard", "espn_status": "STATUS_POSTPONED"}, id="postponed, then"),
    ]

    @pytest.mark.parametrize("metadata", NOT_A_RELEASE)
    def test_a_cancel_that_is_not_a_release_stays_final_on_the_fixtures_path(self, cur, metadata):
        league = _league(cur)
        row = _row(cur, league, _fighter(cur, "Al"), _fighter(cur, "Bo"), CARD, None, "cancelled", metadata)
        _list(cur, league, _pre("555", CARD, "Al", "Bo"))
        got = _match(cur, row)
        assert got["status"] == "cancelled" and got["metadata"] == {**metadata, "season_type": "regular"}
        assert _count_matches(cur) == 1 and _counted() == {}

    def test_the_python_reading_of_a_release_is_the_sql_one(self, cur):
        league = _league(cur)
        al = _fighter(cur, "Al")
        shapes = [
            ("cancelled", {"redrawn_espn_id": X}),
            ("cancelled", {"redrawn_espn_id": X, "status_source": "espn_scoreboard"}),
            ("cancelled", {"redrawn_espn_id": X, "status_source": "espn_scoreboard", "espn_status": "STATUS_CANCELED"}),
            ("cancelled", {"redrawn_espn_id": X, **DROP_PROOF}),
            ("cancelled", {"redrawn_espn_id": X, "status_source": None}),
            ("cancelled", {"redrawn_espn_id": None}),
            ("cancelled", {"redrawn_espn_id": X, "status_source": "operator"}),
            ("cancelled", {"redrawn_espn_id": X, "orphan_of": "t"}),
            ("cancelled", {"redrawn_espn_id": X, "orphan_of": None}),
            ("cancelled", {fu.REOPENED_KEY: X}),
            ("cancelled", DROP_PROOF),
            ("cancelled", {}),
            ("scheduled", {"redrawn_espn_id": X}),
            ("finished", {"redrawn_espn_id": X}),
            ("postponed", {"redrawn_espn_id": X}),
        ]
        verdicts = []
        for i, (status, metadata) in enumerate(shapes):
            row = _row(cur, league, al, _fighter(cur, f"Opponent {i}"), CARD, None, status, metadata)
            cur.execute(f"SELECT {fu.REDRAW_RELEASE_SQL.format(t='m')} AS release FROM matches m WHERE id = %s", (row,))
            in_sql = cur.fetchone()["release"]
            assert bool(in_sql) is fu.redraw_release(status, metadata), (status, metadata, in_sql)
            verdicts.append(bool(in_sql))
        assert verdicts == [True] * 6 + [False] * 9

    @pytest.mark.parametrize(
        "status, metadata",
        [
            ("scheduled", {"redrawn_espn_id": X}),
            ("finished", {"redrawn_espn_id": X}),
            ("cancelled", {}),
            ("cancelled", {"redrawn_espn_id": X, "orphan_of": "t"}),
            ("cancelled", {"redrawn_espn_id": X, "status_source": "operator"}),
        ],
    )
    def test_the_reopen_statement_refuses_a_row_that_is_not_a_release(self, cur, status, metadata):
        """The UPDATE's own guard, one predicate at a time (the Python check normally stops before it)."""
        league = _league(cur)
        row = _row(cur, league, _fighter(cur, "Al"), _fighter(cur, "Bo"), CARD, None, status, metadata)
        before = _match(cur, row)
        cur.execute(fu.REOPEN_REDRAW_SQL, (row,))
        assert cur.fetchone() is None and _match(cur, row) == before

    def test_the_reopen_statement_clears_every_cancel_key_and_keeps_the_rest(self, cur):
        league = _league(cur)
        metadata = {**REDRAWN, **DROP_PROOF, "cancelled_espn_id": "9", "weight_class": "Featherweight"}
        row = _row(cur, league, _fighter(cur, "Al"), _fighter(cur, "Bo"), CARD, None, "cancelled", metadata)
        cur.execute(fu.REOPEN_REDRAW_SQL, (row,))
        assert cur.fetchone() is not None
        got = _match(cur, row)
        assert got["status"] == "scheduled"
        assert got["metadata"] == {"season_type": "regular", "weight_class": "Featherweight", fu.REOPENED_KEY: X}
        assert not set(fu.REOPEN_CLEARS) & set(got["metadata"])

    def test_a_stamped_release_espn_lists_after_all_is_reopened_and_gets_its_result(self, cur):
        # A truncated 'finished' card stamps a fought bout; the next good sweep must still be able to correct it.
        league = _league(cur)
        released, taker = _release_by_the_sweep(cur, league)
        truncated = _comp(X, CARD, "Al", "Cy")
        assert _results(cur, league, truncated) == 1
        assert _match(cur, released)["metadata"] == {**REDRAWN, **DROP_PROOF}
        assert _results(cur, league, truncated, _comp("555", CARD, "Al", "Bo", winner="home")) == 2
        row = _match(cur, released)
        assert (row["status"], row["home_score"], row["external_ids"]) == ("finished", 1, {"espn": "555"})
        assert not {"redrawn_espn_id", "espn_status", "status_source", "dropped_from_event"} & set(row["metadata"])
        assert _counted() == {}

    def test_only_the_listed_release_is_reopened_not_an_older_one_of_the_same_two_fighters(self, cur):
        """Two releases of one ordered pair (a booking re-drawn months ago, and this card's): ESPN listing the
        pairing at this card's slot re-opens the row at that slot and no other. An older row put back to
        'scheduled' with no ESPN id would be what healing attaches a later listing to."""
        league = _league(cur)
        al, bo = _fighter(cur, "Al"), _fighter(cur, "Bo")
        older = _row(cur, league, al, bo, CARD - timedelta(days=120), None, "cancelled", REDRAWN)
        listed = _row(cur, league, al, bo, CARD, None, "cancelled", REDRAWN)
        before, version = _match(cur, older), _tuple_version(cur, older)
        assert _list(cur, league, _pre("555", CARD, "Al", "Bo")) == 1
        assert (_match(cur, listed)["status"], _match(cur, listed)["external_ids"]) == ("scheduled", {"espn": "555"})
        assert _match(cur, older) == before and _tuple_version(cur, older) == version
        assert _count_matches(cur) == 2 and _counted() == {}

    # The known limit (the comment above fu.REDRAW_RELEASE_SQL), under the id ESPN re-drew — the slot drawn BACK,
    # the churn's own "X lists P again" — and under a new one.
    RELISTED_UNDER = pytest.mark.parametrize("comp_id", [X, "555"], ids=["under the same id", "under a new id"])

    def _relist_off_the_slot(self, cur, league, comp_id, sides, when):
        """Al v Bo is a release (re-drawn for Al v Cy under X); ESPN lists Al and Bo again under `comp_id`, off the
        release's slot. Returns (the release, the row that took the slot, the fork, what else the card lists)."""
        released, taker = _release_by_the_sweep(cur, league)
        # Under a new id, X's pairing stays on the card; under X itself it is the pairing ESPN has drawn out again.
        rest = () if comp_id == X else (("Al", "Cy"),)
        _list(cur, league, _pre(comp_id, when, *sides), *(_pre(X, CARD, *pair) for pair in rest))
        assert _count_matches(cur) == 3  # the fork: a third row took the listing
        cur.execute("SELECT id::text AS id FROM matches WHERE external_ids->>'espn' = %s", (comp_id,))
        (fork,) = [r["id"] for r in cur.fetchall()]
        assert fork not in (released, taker)
        assert (_match(cur, released)["status"], _match(cur, released)["metadata"]) == ("cancelled", REDRAWN)
        return released, taker, fork, rest

    @RELISTED_UNDER
    @pytest.mark.parametrize(
        "sides, when",
        [(("Bo", "Al"), CARD), (("Al", "Bo"), CARD + timedelta(hours=1))],
        ids=["the other way round", "at a moved kickoff"],
    )
    def test_known_limit_a_release_relisted_off_its_slot_still_forks_a_row(self, cur, caplog, comp_id, sides, when):
        """Deliberately deferred, and loud rather than silent: the re-open is for a release ESPN lists again AT ITS
        SLOT (the same ordered pair and kickoff). Listed in the other fighter order, or at another kickoff — under
        the same competition id or a new one — nothing resolves to the release: a new row takes the listing and
        later the result. The finished card then refuses to call the release dropped and says so at ERROR on every
        results sweep; the daily mma_stale_bout_cleanup reports the row as an anomaly for a person. A fix must
        change this test."""
        league = _league(cur)
        released, taker, fork, rest = self._relist_off_the_slot(cur, league, comp_id, sides, when)
        finals = [_comp(comp_id, when, *sides)] + [_comp(X, CARD, *pair) for pair in rest]
        assert _results(cur, league, *finals) == len(finals)
        assert (_match(cur, fork)["status"], _match(cur, fork)["home_score"]) == ("finished", 1)
        left = _match(cur, released)
        assert (left["status"], left["metadata"]) == ("cancelled", REDRAWN)  # not re-opened, not stamped
        assert any(f"mma row {released}" in m and "a result missed its row" in m for m in _errors(caplog))
        if rest:  # X's pairing was fought
            assert _match(cur, taker)["status"] == "finished"
        else:  # X's pairing was itself re-drawn out, and the finished card does not list it: proven dropped
            assert _match(cur, taker)["metadata"] == {**REDRAWN, **DROP_PROOF}
        assert _count_matches(cur) == 3 and _counted() == {}

    @RELISTED_UNDER
    def test_known_limit_a_fork_and_a_final_listed_the_releases_way_round_record_no_result(self, cur, caplog, comp_id):
        """The same fork in the other fighter order, and ESPN flips the order back for the final: the fork holds
        the competition id but not that order, the release holds the order but is 'cancelled'. No row takes the
        result. Loud: refused and counted (results_refused, exit 3) on every sweep until a person folds the two
        rows. A fix must change this test."""
        league = _league(cur)
        released, taker, fork, rest = self._relist_off_the_slot(cur, league, comp_id, ("Bo", "Al"), CARD)
        finals = [_comp(comp_id, CARD, "Al", "Bo", winner="home")] + [_comp(X, CARD, *pair) for pair in rest]
        assert _results(cur, league, *finals) == len(rest)
        assert _counted() == {"results_refused": 1} and fu.identity_exit_code(MMA) == fu.IDENTITY_EXIT_CODE
        stuck = _match(cur, fork)
        assert (stuck["status"], stuck["home_score"], stuck["external_ids"]) == ("scheduled", None, {"espn": comp_id})
        left = _match(cur, released)
        assert (left["status"], left["home_score"], left["metadata"]) == ("cancelled", None, REDRAWN)
        refusal = [m for m in _errors(caplog) if m.startswith("Refusing the mma result for Al vs Bo")]
        assert len(refusal) == 1 and f"row {released} at that slot" in refusal[0]
        assert f"a re-drawn slot of ESPN {X} that was not re-opened" in refusal[0]
        assert any(f"mma row {released}" in m and "a result missed its row" in m for m in _errors(caplog))
        assert _count_matches(cur) == 3


# ── the row lock of the re-open ───────────────────────────────────────


class TestTheRowLock:
    """The row a competition is about to be written to is read and locked until the sweep commits
    (fu.REDRAW_ROW_SQL), for every resolved bout of every MMA sweep. FOR NO KEY UPDATE: every other writer of the
    row waits, and a child-row insert (which takes FOR KEY SHARE on its parent match) does not. Under FOR UPDATE
    the 15-minute fixtures sweep waited on the odds job's transaction and deadlocked with it."""

    UPCOMING = NOW + timedelta(days=5)
    BOUTS = (_pre("901", UPCOMING, "Al", "Bo"), _pre("902", UPCOMING, "Cy", "Di"))

    OTHER_WRITERS = [
        pytest.param("UPDATE matches SET venue = 'elsewhere' WHERE id = %s", id="an UPDATE"),
        pytest.param("DELETE FROM matches WHERE id = %s", id="a DELETE"),
        pytest.param("SELECT 1 FROM matches WHERE id = %s FOR UPDATE", id="the daily clean-up's FOR UPDATE"),
        pytest.param("SELECT 1 FROM matches WHERE id = %s FOR SHARE", id="a FOR SHARE read"),
    ]

    @pytest.mark.parametrize("statement", OTHER_WRITERS)
    def test_another_writer_of_the_row_waits_until_the_sweep_commits(self, dsn, statement):
        sweep, other = psycopg2.connect(**dsn), psycopg2.connect(**dsn)
        try:
            with sweep.cursor(cursor_factory=RealDictCursor) as c:
                row = _row(c, _league(c), _fighter(c, "Al"), _fighter(c, "Bo"), CARD)  # an ordinary scheduled row
            sweep.commit()
            with sweep.cursor(cursor_factory=RealDictCursor) as c, other.cursor() as o:
                assert fu._reopen_redrawn_release(c, MMA, row, "555") is False  # read, not a release, not written
                o.execute("SET lock_timeout = '200ms'")
                with pytest.raises(psycopg2.errors.LockNotAvailable):
                    o.execute(statement, (row,))
                other.rollback()
                sweep.commit()
                o.execute(statement, (row,))  # free once it commits
                assert o.rowcount == 1
        finally:
            sweep.close()
            other.close()

    def _two_upcoming_bouts(self, dsn):
        conn = psycopg2.connect(**dsn)
        with conn.cursor(cursor_factory=RealDictCursor) as c:
            league = _league(c)
            assert _list(c, league, *self.BOUTS) == 2
            bouts = _id_of(c, "Al", "Bo"), _id_of(c, "Cy", "Di")
        conn.commit()
        conn.close()
        return league, bouts

    def test_the_fixtures_sweep_and_the_odds_job_do_not_wait_on_each_other(self, dsn):
        """fetch_live_odds writes a whole sport in one transaction, and each of its inserts holds FOR KEY SHARE on
        the bout's row until that transaction commits. The meeting that ended in 'deadlock detected' under FOR
        UPDATE, one step at a time: the odds job has written bout 2; the fixtures sweep goes over bout 1, then
        bout 2; the odds job goes on to bout 1; both commit. lock_timeout turns any wait into a failure."""
        league, (bout_1, bout_2) = self._two_upcoming_bouts(dsn)
        sweep, odds = psycopg2.connect(**dsn), psycopg2.connect(**dsn)
        try:
            with sweep.cursor(cursor_factory=RealDictCursor) as c, odds.cursor(cursor_factory=RealDictCursor) as o:
                c.execute("SET lock_timeout = '500ms'")
                o.execute("SET lock_timeout = '500ms'")
                assert flo.insert_snapshot_row(o, bout_2, "book", "moneyline", "home", 1.9, None) is True
                assert _list(c, league, *self.BOUTS) == 2  # the sweep does not wait for the odds job's bout 2 ...
                assert (
                    flo.insert_snapshot_row(o, bout_1, "book", "moneyline", "home", 2.1, None) is True
                )  # ... nor it for us
                assert flo.insert_odds_row(o, bout_1, "book", "moneyline", "home", 2.1, None) == flo.ODDS_INSERTED
                odds.commit()
                sweep.commit()
                c.execute("SELECT match_id::text AS match_id FROM odds_snapshots")
                assert sorted(r["match_id"] for r in c.fetchall()) == sorted([bout_1, bout_2])
                assert [_match(c, bout)["status"] for bout in (bout_1, bout_2)] == ["scheduled", "scheduled"]
        finally:
            sweep.close()
            odds.close()

    PAST = (_pre("911", CARD, "Al", "Bo"), _pre("912", CARD, "Cy", "Di"))
    FINALS = (_comp("911", CARD, "Al", "Bo"), _comp("912", CARD, "Cy", "Di"))

    def test_the_results_sweep_and_the_odds_job_do_not_wait_on_each_other(self, dsn):
        """The same meeting on the results path, where the result-kind read (fu.RESULT_KIND_SQL) locks the row a
        second time, after the re-open's read. Under FOR UPDATE that second read waited on the odds job's FOR KEY
        SHARE while the sweep already held FOR NO KEY UPDATE on the row, so a job that then wrote the match row
        itself deadlocked with the sweep. One step at a time: the odds job has written bout 2; between the sweep's
        two reads of a row the odds job writes bout 1 too; the sweep records both finals and commits; the odds job
        then writes bout 1's matches row and commits. lock_timeout turns any wait into a failure."""
        conn = psycopg2.connect(**dsn)
        with conn.cursor(cursor_factory=RealDictCursor) as c:
            league = _league(c)
            assert _list(c, league, *self.PAST) == 2
            bout_1, bout_2 = _id_of(c, "Al", "Bo"), _id_of(c, "Cy", "Di")
        conn.commit()
        conn.close()
        sweep, odds = psycopg2.connect(**dsn), psycopg2.connect(**dsn)
        try:
            with sweep.cursor(cursor_factory=RealDictCursor) as c, odds.cursor(cursor_factory=RealDictCursor) as o:
                c.execute("SET lock_timeout = '500ms'")
                o.execute("SET lock_timeout = '500ms'")
                assert flo.insert_snapshot_row(o, bout_2, "book", "moneyline", "home", 1.9, None) is True
                inserted: list[bool] = []

                def the_odds_job_on_bout_1(_sweep_cursor):
                    # the sweep has read the row it writes (fu.REDRAW_ROW_SQL) and holds it until it commits
                    if not inserted:
                        inserted.append(flo.insert_snapshot_row(o, bout_1, "book", "moneyline", "home", 2.1, None))

                between = _WriterInBetween(c, fu.RESULT_KIND_SQL, the_odds_job_on_bout_1)
                assert _results(between, league, *self.FINALS) == 2  # the sweep waits on neither bout ...
                assert inserted == [True] and between.let_in == 2  # ... nor the odds job on the sweep
                sweep.commit()
                o.execute("UPDATE matches SET venue = 'the odds job' WHERE id = %s", (bout_1,))
                odds.commit()
                for bout in (bout_1, bout_2):
                    row = _match(c, bout)
                    assert (row["status"], row["home_score"], row["away_score"]) == ("finished", 1, 0)
                assert _get(c, "matches", bout_1, "venue") == {"venue": "the odds job"}
                c.execute("SELECT match_id::text AS match_id FROM odds_snapshots")
                assert sorted(r["match_id"] for r in c.fetchall()) == sorted([bout_1, bout_2])
                assert _counted() == {}
        finally:
            sweep.close()
            odds.close()

    def test_a_reopen_does_not_wait_on_the_odds_job_either(self, dsn):
        """The same for the row the lock is there for: a re-draw release ESPN lists again, with a price the odds
        job is still writing. The re-open goes through; the odds job's row stays on the bout."""
        conn = psycopg2.connect(**dsn)
        with conn.cursor(cursor_factory=RealDictCursor) as c:
            league = _league(c)
            released, _ = _release_by_the_sweep(c, league, when=self.UPCOMING)
        conn.commit()
        conn.close()
        sweep, odds = psycopg2.connect(**dsn), psycopg2.connect(**dsn)
        try:
            with sweep.cursor(cursor_factory=RealDictCursor) as c, odds.cursor(cursor_factory=RealDictCursor) as o:
                c.execute("SET lock_timeout = '500ms'")
                assert flo.insert_snapshot_row(o, released, "book", "moneyline", "home", 1.9, None) is True
                assert _list(c, league, _pre(X, self.UPCOMING, "Al", "Bo")) == 1
                sweep.commit()
                odds.commit()
                row = _match(c, released)
                assert (row["status"], row["external_ids"]) == ("scheduled", {"espn": X})
                c.execute("SELECT count(*) AS n FROM odds_snapshots WHERE match_id = %s", (released,))
                assert c.fetchone()["n"] == 1
        finally:
            sweep.close()
            odds.close()


# ── a finished card proves a release never fought ─────────────────────


class TestStamp:
    def _setup(self, cur):
        league = _league(cur)
        f = {n: _fighter(cur, n) for n in ("Al", "Bo", "Cy", "Di", "Ed", "Fy")}
        return league, f

    CARD_WITHOUT_AL_V_BO = (_comp("222", CARD, "Cy", "Di"), _comp("333", MAIN, "Ed", "Fy"))

    def test_a_release_never_listed_again_is_stamped_once_the_card_finishes(self, cur, caplog):
        league = _league(cur)
        released, taker = _release_by_the_sweep(cur, league)  # made by the sweep: Al v Bo released for Al v Cy
        assert _match(cur, released)["metadata"] == REDRAWN
        with caplog.at_level(logging.WARNING):
            assert fu.cancel_dropped_bouts(cur, MMA, league, [_card(EVENT, _comp(X, CARD, "Al", "Cy"))]) == 0
        row = _match(cur, released)
        # The exact row: still cancelled, no ESPN id, the prior keys plus the stamp, the release's marker kept.
        assert row["status"] == "cancelled" and row["external_ids"] == {}
        assert row["metadata"] == {**REDRAWN, **DROP_PROOF}
        assert (row["home_score"], row["away_score"]) == (None, None)
        assert fu.espn_cancelled(row["status"], row["metadata"]) is False  # neither upsert revives it
        assert any(f"Stamped mma row {released}" in r.getMessage() for r in caplog.records)
        assert _match(cur, taker)["status"] == "scheduled"  # listed: left to its own result
        # Once: the next sweeps read it as proven — not a candidate, so not written and nothing logged about it.
        version = _tuple_version(cur, released)
        caplog.clear()
        assert fu.cancel_dropped_bouts(cur, MMA, league, [_card(EVENT, _comp(X, CARD, "Al", "Cy"))]) == 0
        assert _tuple_version(cur, released) == version and _match(cur, released) == row
        assert not [r for r in caplog.records if released in r.getMessage()]

    def test_neither_upsert_revives_a_stamped_release(self, cur):
        league, f = self._setup(cur)
        row = _row(cur, league, f["Al"], f["Bo"], CARD, None, "cancelled", {**REDRAWN, **DROP_PROOF})
        assert fu.insert_scheduled_match(cur, MMA, league, f["Al"], f["Bo"], CARD, None) == 1
        assert _match(cur, row)["status"] == "cancelled"
        assert fu.insert_finished_match(cur, MMA, league, f["Al"], f["Bo"], CARD, None, 1, 0, {}) == 0
        assert _match(cur, row)["status"] == "cancelled"

    def test_a_legacy_release_still_holding_an_espn_id_loses_it_to_the_stamp(self, cur):
        league, f = self._setup(cur)
        row = _row(cur, league, f["Al"], f["Bo"], CARD, X, "cancelled", REDRAWN)
        assert fu.cancel_dropped_bouts(cur, MMA, league, [_card(EVENT, *self.CARD_WITHOUT_AL_V_BO)]) == 0
        got = _match(cur, row)
        assert (got["status"], got["external_ids"]) == ("cancelled", {})
        assert got["metadata"] == {**REDRAWN, **DROP_PROOF, "cancelled_espn_id": X}

    def test_a_release_with_stale_espn_status_metadata_is_stamped_over(self, cur):
        """ESPN cancelled the bout, listed it again, then re-drew its slot: the release carries the old cancel's
        keys. Built by the sweep itself."""
        league = _league(cur)
        _list(cur, league, _pre(X, CARD, "Al", "Bo"))
        row = _id_of(cur, "Al", "Bo")
        _list(cur, league, _comp(X, CARD, "Al", "Bo", winner=None, name="STATUS_CANCELED"))
        cancelled_by_espn = {"espn_status": "STATUS_CANCELED", "status_source": "espn_scoreboard"}
        assert _match(cur, row)["metadata"] == {"season_type": "regular", **cancelled_by_espn, "cancelled_espn_id": X}
        _list(cur, league, _pre(X, CARD, "Al", "Bo"))  # listed again: ESPN's own cancel is correctable
        assert (_match(cur, row)["status"], _match(cur, row)["external_ids"]) == ("scheduled", {"espn": X})
        _list(cur, league, _pre(X, CARD, "Al", "Cy"))  # and now the slot is re-drawn
        stale = _match(cur, row)
        assert stale["status"] == "cancelled" and stale["metadata"]["espn_status"] == "STATUS_CANCELED"
        assert stale["metadata"]["redrawn_espn_id"] == X
        assert fu.cancel_dropped_bouts(cur, MMA, league, [_card(EVENT, _comp(X, CARD, "Al", "Cy"))]) == 0
        got = _match(cur, row)
        assert got["status"] == "cancelled" and got["external_ids"] == {}
        assert got["metadata"] == {**REDRAWN, **DROP_PROOF, "cancelled_espn_id": X}

    def test_a_future_dated_release_and_one_outside_the_window_are_not_stamped(self, cur):
        league, f = self._setup(cur)
        # ESPN cancels a whole card on the morning of the event: every competition is 'post' before any kickoff.
        # Two hours ahead of the database's own clock, read in this transaction: the NOW() the candidate queries
        # compare with (the import-time NOW would let a run that stalls two hours stamp this row).
        cur.execute("SELECT now() AS now")
        soon = cur.fetchone()["now"].astimezone(timezone.utc).replace(second=0, microsecond=0) + timedelta(hours=2)
        future = _row(cur, league, f["Al"], f["Bo"], soon, None, "cancelled", REDRAWN)
        late = CARD + timedelta(hours=fu.CARD_WINDOW_HOURS + 4)
        far = _row(cur, league, f["Al"], f["Fy"], late, None, "cancelled", REDRAWN)
        inside = _row(cur, league, f["Al"], f["Cy"], CARD, None, "cancelled", REDRAWN)  # the control
        cards = [
            _card("601", _comp("777", soon, "Cy", "Di", winner=None, name="STATUS_CANCELED")),
            _card(EVENT, _comp("222", CARD, "Ed", "Di")),
        ]
        assert fu.cancel_dropped_bouts(cur, MMA, league, cards) == 0
        assert _match(cur, future)["metadata"] == REDRAWN and _match(cur, far)["metadata"] == REDRAWN
        assert _match(cur, inside)["metadata"] == {**REDRAWN, **DROP_PROOF}

    def test_a_card_speaks_for_six_hours_either_side_and_no_more(self, cur):
        """In absolute hours, so the constant itself is pinned (every other window test moves with
        fu.CARD_WINDOW_HOURS). Widened to a day, a finished card would cancel the dropped rows of the card held the
        day before or after and stamp their releases with ITS event id: the proof the daily clean-up deletes on."""
        league, f = self._setup(cur)
        first, last = CARD, MAIN  # the first and the last bout of CARD_WITHOUT_AL_V_BO
        at_the_edge, just_past = timedelta(hours=6), timedelta(hours=6, minutes=1)
        kickoffs = {
            "inside, before": first - at_the_edge,
            "inside, after": last + at_the_edge,
            "outside, before": first - just_past,
            "outside, after": last + just_past,
        }
        releases = {k: _row(cur, league, f["Al"], f["Bo"], t, None, "cancelled", REDRAWN) for k, t in kickoffs.items()}
        dropped = {k: _row(cur, league, f["Bo"], f["Al"], t, f"11{i}") for i, (k, t) in enumerate(kickoffs.items())}
        assert fu.cancel_dropped_bouts(cur, MMA, league, [_card(EVENT, *self.CARD_WITHOUT_AL_V_BO)]) == 2
        for where in kickoffs:
            inside = where.startswith("inside")
            assert _match(cur, releases[where])["metadata"] == ({**REDRAWN, **DROP_PROOF} if inside else REDRAWN), where
            assert _match(cur, dropped[where])["status"] == ("cancelled" if inside else "scheduled"), where

    @pytest.mark.parametrize(
        "card, why",
        [
            (_card(EVENT, _comp("222", CARD, "Cy", "Di"), _comp("333", MAIN, "TBA", "Fy")), "could not be parsed"),
            (_card(EVENT, _comp("222", CARD, "Cy", "Di"), _comp("333", MAIN, "Ed", "Zed")), "'Zed' resolved to no row"),
            # ESPN orders UFC competitors freely: the fighter with no row is as often the first one listed.
            (_card(EVENT, _comp("222", CARD, "Cy", "Di"), _comp("333", MAIN, "Zed", "Ed")), "'Zed' resolved to no row"),
            (
                _card(EVENT, _comp("222", CARD, "Cy", "Di"), _comp("333", MAIN, "Zed", "Zod")),
                "'Zed' and 'Zod' resolved to no row",
            ),
            (_card(EVENT, _comp("222", CARD, "Cy", "Di"), _comp("333", MAIN, "Ed", "Fy", state="in")), None),
        ],
        ids=[
            "an unparseable competition",
            "an unresolved side",
            "an unresolved first side",
            "two unresolved sides",
            "an unfinished card",
        ],
    )
    def test_a_card_that_proves_nothing_stamps_nothing_and_cancels_nothing(self, cur, caplog, card, why):
        league, f = self._setup(cur)
        release = _row(cur, league, f["Al"], f["Bo"], CARD, None, "cancelled", REDRAWN)
        dropped = _row(cur, league, f["Al"], f["Fy"], CARD, "111")  # 'scheduled' under an id the card does not list
        with caplog.at_level(logging.WARNING):
            assert fu.cancel_dropped_bouts(cur, MMA, league, [card]) == 0
        assert _match(cur, release)["metadata"] == REDRAWN
        assert _match(cur, dropped)["status"] == "scheduled"
        if why:
            said = [r.getMessage() for r in caplog.records if f"mma card {EVENT}" in r.getMessage()]
            assert len(said) == 1 and why in said[0] and "cannot prove a bout absent" in said[0]

    def test_a_card_with_both_corners_of_a_bout_on_one_row_proves_nothing(self, cur, caplog):
        """ESPN gives both corners of a competition one athlete id, so both resolve to the same fighter row: two
        sides, one team id. The pairing that competition stands for is unknown, so the card proves nothing."""
        league = _league(cur)
        f = {n: _fighter(cur, n) for n in ("Al", "Bo", "Cy", "Di", "Fy")}
        ed = _fighter(cur, "Ed", "55")
        release = _row(cur, league, f["Al"], f["Bo"], CARD, None, "cancelled", REDRAWN)
        dropped = _row(cur, league, f["Al"], f["Fy"], CARD, "111")
        card = _card(EVENT, _comp("222", CARD, "Cy", "Di"), _comp("333", MAIN, ("Ed", "55"), ("Eddie", "55")))
        with caplog.at_level(logging.WARNING):
            assert fu.cancel_dropped_bouts(cur, MMA, league, [card]) == 0
        assert _match(cur, release)["metadata"] == REDRAWN
        assert _match(cur, dropped)["status"] == "scheduled"
        said = [r.getMessage() for r in caplog.records if f"mma card {EVENT}" in r.getMessage()]
        assert len(said) == 1 and f"'Ed' and 'Eddie' resolve to one row ({ed})" in said[0]
        assert "cannot prove a bout absent" in said[0]

    def test_the_same_card_with_every_side_resolved_does_both(self, cur):
        # The control for the test above: nothing but the unresolved side stopped it.
        league, f = self._setup(cur)
        release = _row(cur, league, f["Al"], f["Bo"], CARD, None, "cancelled", REDRAWN)
        dropped = _row(cur, league, f["Al"], f["Fy"], CARD, "111")
        _fighter(cur, "Zed")
        card = _card(EVENT, _comp("222", CARD, "Cy", "Di"), _comp("333", MAIN, "Ed", "Zed"))
        assert fu.cancel_dropped_bouts(cur, MMA, league, [card]) == 1
        assert _match(cur, release)["metadata"] == {**REDRAWN, **DROP_PROOF}
        assert _match(cur, dropped)["status"] == "cancelled"

    def test_a_side_refused_over_an_identity_conflict_stops_the_card_too(self, cur, caplog):
        """A re-listed re-draw whose fighter ESPN now gives another athlete id: the sweep refuses the competition
        (team_conflicts), so the pairing is missing from the card's pairs — and the card proves nothing."""
        league = _league(cur)
        ids = {name: _fighter(cur, name, athlete) for name, athlete in (("Al", "11"), ("Bo", "22"), ("Cy", "33"))}
        _fighter(cur, "Di", "44")
        release = _row(cur, league, ids["Al"], ids["Bo"], CARD, None, "cancelled", REDRAWN)
        dropped = _row(cur, league, ids["Al"], ids["Cy"], CARD, "111")  # 'scheduled' under an id the card drops
        card = (_comp("555", CARD, ("Al", "11"), ("Bo", "99")), _comp("222", CARD, ("Cy", "33"), ("Di", "44")))
        assert _results(cur, league, *card) == 1
        assert _counted() == {"team_conflicts": 1}
        assert _match(cur, release)["metadata"] == REDRAWN  # fought, by all we know: never stamped as dropped
        assert _match(cur, dropped)["status"] == "scheduled"
        assert any("'Bo' resolved to no row" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("order", ["same", "reversed"])
    def test_a_release_whose_pairing_is_on_the_card_is_left_and_logged_as_a_missed_result(self, cur, caplog, order):
        league, f = self._setup(cur)
        release = _row(cur, league, f["Al"], f["Bo"], CARD - timedelta(hours=1), None, "cancelled", REDRAWN)
        sides = ("Al", "Bo") if order == "same" else ("Bo", "Al")
        # The bout was fought under 222 and its result went to another row (it is inserted at the card's time).
        assert _results(cur, league, _comp("222", CARD, *sides)) == 1
        assert _match(cur, release)["metadata"] == REDRAWN
        errors = [m for m in _errors(caplog) if f"mma row {release}" in m]
        assert len(errors) == 1 and "its two fighters are on the card" in errors[0]
        assert "a result missed its row" in errors[0] and "Not stamped" in errors[0]

    def test_a_release_whose_espn_id_the_sweep_lists_elsewhere_is_left(self, cur, caplog):
        league, f = self._setup(cur)
        release = _row(cur, league, f["Al"], f["Bo"], CARD, X, "cancelled", REDRAWN)
        cards = [
            _card(EVENT, *self.CARD_WITHOUT_AL_V_BO),
            _card("601", _pre(X, NOW + timedelta(days=20), "Al", "Bo")),  # moved to a later card, not yet swept there
        ]
        assert fu.cancel_dropped_bouts(cur, MMA, league, cards) == 0
        got = _match(cur, release)
        assert got["metadata"] == REDRAWN and got["external_ids"] == {"espn": X}
        assert any(f"this sweep lists its ESPN competition {X}" in m for m in _errors(caplog))

    @pytest.mark.parametrize("metadata", TestReopen.NOT_A_RELEASE)
    def test_a_cancel_that_is_not_a_release_is_never_stamped(self, cur, caplog, metadata):
        league, f = self._setup(cur)
        row = _row(cur, league, f["Al"], f["Bo"], CARD, None, "cancelled", metadata)
        version = _tuple_version(cur, row)
        with caplog.at_level(logging.WARNING):
            assert fu.cancel_dropped_bouts(cur, MMA, league, [_card(EVENT, *self.CARD_WITHOUT_AL_V_BO)]) == 0
        assert _match(cur, row)["metadata"] == metadata and _tuple_version(cur, row) == version
        # Not even read as a candidate: one the stamp's own guard had to refuse would be an ERROR ('changed while
        # stamping') on every 15-minute sweep for the 3 days the card stays in the window.
        assert _errors(caplog) == [] and not [r for r in caplog.records if row in r.getMessage()]

    @pytest.mark.parametrize("status, scores", [("finished", (1, 0)), ("postponed", (None, None))])
    def test_a_row_that_is_not_cancelled_is_never_a_candidate_for_the_stamp(self, cur, caplog, status, scores):
        # The release's marker on a row with another status (written by hand, or left by a repair).
        league, f = self._setup(cur)
        row = _row(cur, league, f["Al"], f["Bo"], CARD, None, status, REDRAWN, scores=scores)
        before, version = _match(cur, row), _tuple_version(cur, row)
        with caplog.at_level(logging.WARNING):
            assert fu.cancel_dropped_bouts(cur, MMA, league, [_card(EVENT, *self.CARD_WITHOUT_AL_V_BO)]) == 0
        assert _match(cur, row) == before and _tuple_version(cur, row) == version
        assert _errors(caplog) == [] and not [r for r in caplog.records if row in r.getMessage()]

    def test_a_release_that_changed_before_the_stamp_is_reported_and_not_logged_as_stamped(self, cur, caplog):
        """Between the candidate read and the guarded stamp another writer can commit (the grader, an operator
        tool, the daily clean-up). The stamp then matches nothing: an ERROR, never a 'Stamped' line for a row that
        was not stamped."""
        league, f = self._setup(cur)
        release = _row(cur, league, f["Al"], f["Bo"], CARD, None, "cancelled", REDRAWN)
        claimed = {**REDRAWN, "status_source": "operator"}

        def someone_claims_the_cancel(real):
            real.execute("UPDATE matches SET metadata = %s::jsonb WHERE id = %s", (json.dumps(claimed), release))

        sweep = _WriterInBetween(cur, fu.STAMP_REDRAW_SQL, someone_claims_the_cancel)
        with caplog.at_level(logging.WARNING):
            assert fu.cancel_dropped_bouts(sweep, MMA, league, [_card(EVENT, *self.CARD_WITHOUT_AL_V_BO)]) == 0
        assert sweep.let_in == 1
        assert _match(cur, release)["metadata"] == claimed
        said = [r for r in caplog.records if release in r.getMessage()]
        assert [r.levelname for r in said] == ["ERROR"] and "changed while stamping" in said[0].getMessage()

    def test_a_row_that_changed_before_the_cancel_is_reported_and_not_counted(self, cur, caplog):
        # The same for the 'scheduled' row a finished card no longer lists: ESPN postpones it in between.
        league, f = self._setup(cur)
        dropped = _row(cur, league, f["Al"], f["Bo"], CARD, "111")

        def it_is_postponed(real):
            real.execute("UPDATE matches SET status = 'postponed' WHERE id = %s", (dropped,))

        sweep = _WriterInBetween(cur, fu.STATUS_UPDATE_SQL, it_is_postponed)
        with caplog.at_level(logging.WARNING):
            assert fu.cancel_dropped_bouts(sweep, MMA, league, [_card(EVENT, *self.CARD_WITHOUT_AL_V_BO)]) == 0
        assert sweep.let_in == 1
        got = _match(cur, dropped)
        assert (got["status"], got["external_ids"], got["metadata"]) == ("postponed", {"espn": "111"}, {})
        said = [r for r in caplog.records if dropped in r.getMessage()]
        assert [r.levelname for r in said] == ["ERROR"] and "changed while cancelling" in said[0].getMessage()

    def test_a_row_with_one_fighter_on_the_card_is_left_for_the_clean_up_not_for_the_orphan_tool(self, cur, caplog):
        """An opponent change and one fighter under two rows look the same from here, and only the latter was
        fought. repair_fixture_orphans cannot tell them apart either (it would delete the row as 'no twin'): the
        line points at the daily clean-up's report and at the tool that folds a second spelling."""
        league, f = self._setup(cur)
        row = _row(cur, league, f["Cy"], f["Bo"], CARD)  # no ESPN id; Cy is on the card, against Di
        before = _match(cur, row)
        with caplog.at_level(logging.WARNING):
            assert fu.cancel_dropped_bouts(cur, MMA, league, [_card(EVENT, *self.CARD_WITHOUT_AL_V_BO)]) == 0
        assert _match(cur, row) == before
        said = [r for r in caplog.records if row in r.getMessage()]
        assert [r.levelname for r in said] == ["WARNING"]
        line = said[0].getMessage()
        assert "left 'scheduled' for a person" in line and "mma_stale_bout_cleanup" in line
        assert "merge_mma_fighters.py" in line and "repair_fixture_orphans" not in line

    @pytest.mark.parametrize("sport, league_args", OTHER_LEAGUES)
    def test_a_finished_ufc_card_never_stamps_another_leagues_release(self, cur, sport, league_args):
        """Tennis keeps a re-drawn slot final, and its re-draws are routine (25-50 a week): one whose kickoff falls
        inside a UFC card's window must not get that card's stamp. Nor may a bout of another MMA league. The stamp
        itself carries no league predicate: the candidate read is the only thing between the two."""
        league, f = self._setup(cur)
        control = _row(cur, league, f["Al"], f["Bo"], CARD, None, "cancelled", REDRAWN)
        other = _other_league_row(cur, sport, league_args, "cancelled", dict(REDRAWN))
        before, version = _match(cur, other), _tuple_version(cur, other)
        assert fu.cancel_dropped_bouts(cur, MMA, league, [_card(EVENT, *self.CARD_WITHOUT_AL_V_BO)]) == 0
        assert _match(cur, control)["metadata"] == {**REDRAWN, **DROP_PROOF}  # the UFC release is stamped
        assert _match(cur, other) == before and _tuple_version(cur, other) == version

    @pytest.mark.parametrize("sport, league_args", OTHER_LEAGUES)
    def test_a_finished_ufc_card_never_cancels_another_leagues_scheduled_row(self, cur, sport, league_args):
        league, f = self._setup(cur)
        control = _row(cur, league, f["Al"], f["Bo"], CARD, "111")
        other = _other_league_row(cur, sport, league_args, "scheduled", {}, espn="9001")
        before, version = _match(cur, other), _tuple_version(cur, other)
        assert fu.cancel_dropped_bouts(cur, MMA, league, [_card(EVENT, *self.CARD_WITHOUT_AL_V_BO)]) == 1
        assert _match(cur, control)["status"] == "cancelled"  # the UFC row the card dropped
        assert _match(cur, other) == before and _tuple_version(cur, other) == version

    @pytest.mark.parametrize(
        "status, metadata",
        [
            ("scheduled", REDRAWN),
            ("finished", REDRAWN),
            ("cancelled", {"season_type": "regular"}),
            ("cancelled", {**REDRAWN, "orphan_of": "t"}),
            ("cancelled", {**REDRAWN, "status_source": "operator"}),
            ("cancelled", {**REDRAWN, **DROP_PROOF}),
        ],
    )
    def test_the_stamp_statement_refuses_a_row_that_is_not_an_unproven_release(self, cur, status, metadata):
        """The UPDATE's own guard, one predicate at a time (the candidate read normally stops before it)."""
        league, f = self._setup(cur)
        row = _row(cur, league, f["Al"], f["Bo"], CARD, X, status, metadata)
        before = _match(cur, row)
        cur.execute(fu.STAMP_REDRAW_SQL, (json.dumps({**DROP_PROOF, "cancelled_espn_id": X}), X, row))
        assert cur.fetchone() is None and _match(cur, row) == before

    def test_the_stamp_never_writes_the_status(self, cur):
        league, f = self._setup(cur)
        row = _row(cur, league, f["Al"], f["Bo"], CARD, X, "cancelled", REDRAWN)
        cur.execute(fu.STAMP_REDRAW_SQL, (json.dumps(DROP_PROOF), None, row))
        assert cur.fetchone() is not None
        got = _match(cur, row)
        assert (got["status"], got["external_ids"]) == ("cancelled", {"espn": X})  # no id given: every id kept
        assert "status" not in fu.STAMP_REDRAW_SQL.split("WHERE")[0].replace("status_source", "")

    def test_a_tennis_sweep_stamps_nothing(self, cur):
        league, f = self._setup(cur)
        row = _row(cur, league, f["Al"], f["Bo"], CARD, None, "cancelled", REDRAWN)
        tennis = fu.SPORT_CONFIGS["tennis"]
        assert fu.cancel_dropped_bouts(cur, tennis, league, [_card(EVENT, *self.CARD_WITHOUT_AL_V_BO)]) == 0
        assert _match(cur, row)["metadata"] == REDRAWN

    def test_the_grader_voids_an_open_rec_on_a_stamped_release_as_on_any_cancelled_row(self, cur):
        league, f = self._setup(cur)
        row = _row(cur, league, f["Al"], f["Bo"], CARD, None, "cancelled", REDRAWN)
        rec = _rec(cur, row, _prediction(cur, row))
        fu.cancel_dropped_bouts(cur, MMA, league, [_card(EVENT, *self.CARD_WITHOUT_AL_V_BO)])
        assert gcm.void_recs_on_cancelled_matches(cur) == (1, 0)
        assert _get(cur, "betting_recommendations", rec, "status", "actual_result") == {
            "status": "void",
            "actual_result": gcm.CANCELLED_VOID_RESULT,
        }


# ── a refused result is loud ──────────────────────────────────────────


class TestRefusedResult:
    @pytest.mark.parametrize("metadata", TestReopen.NOT_A_RELEASE)
    def test_a_final_for_a_row_cancelled_on_purpose_is_counted_and_the_run_exits_3(self, cur, caplog, metadata):
        league = _league(cur)
        row = _row(cur, league, _fighter(cur, "Al"), _fighter(cur, "Bo"), CARD, None, "cancelled", metadata)
        before, version = _match(cur, row), _tuple_version(cur, row)
        assert _results(cur, league, _comp("555", CARD, "Al", "Bo", winner="home")) == 0
        assert _match(cur, row) == before and _tuple_version(cur, row) == version
        assert _counted() == {"results_refused": 1}
        assert fu.identity_exit_code(MMA) == fu.IDENTITY_EXIT_CODE == 3
        refusal = [m for m in _errors(caplog) if m.startswith("Refusing the mma result for Al vs Bo")]
        assert len(refusal) == 1 and f"row {row} at that slot is 'cancelled' on purpose" in refusal[0]
        assert "ESPN reports the bout final 1-0" in refusal[0]
        assert any(
            "1 fight-card result(s) ESPN reports final for a row cancelled on purpose" in m for m in _errors(caplog)
        )

    TWIN = "00000000-0000-0000-0000-000000000001"

    @pytest.mark.parametrize(
        "metadata, why",
        [
            ({}, "cancelled by hand or by a tool, not by a cancel ESPN reported"),
            ({"orphan_of": TWIN}, f"a duplicate retired by label (metadata.orphan_of {TWIN}): the result belongs on"),
            # A duplicate that was a re-drawn slot first is a duplicate: the repair is its twin, not a fork.
            (
                {"redrawn_espn_id": X, "orphan_of": TWIN},
                f"a duplicate retired by label (metadata.orphan_of {TWIN}): the result belongs on",
            ),
            (
                {"redrawn_espn_id": X, "status_source": "operator"},
                f"a re-drawn slot of ESPN {X} that was not re-opened",
            ),
        ],
        ids=["an operator's cancel", "a duplicate", "a duplicate that was a re-draw first", "another status_source"],
    )
    def test_the_refusal_names_what_made_the_cancel_final(self, cur, caplog, metadata, why):
        """The one sentence that points the operator at the repair."""
        league = _league(cur)
        _row(cur, league, _fighter(cur, "Al"), _fighter(cur, "Bo"), CARD, None, "cancelled", metadata)
        assert _results(cur, league, _comp("555", CARD, "Al", "Bo")) == 0
        refusal = [m for m in _errors(caplog) if m.startswith("Refusing the mma result")]
        assert len(refusal) == 1 and f"is 'cancelled' on purpose ({why}" in refusal[0]

    def test_a_release_the_id_cannot_reach_is_refused_loudly_not_reopened(self, cur, caplog):
        """ESPN re-used the id of a finished bout for this pairing: the id resolves that other row, which cannot be
        released or moved, so the release at the slot is not the row this competition resolved to."""
        league = _league(cur)
        al, bo, cy, di = (_fighter(cur, n) for n in ("Al", "Bo", "Cy", "Di"))
        _row(cur, league, cy, di, CARD, Y, "finished", {}, scores=(1, 0))
        release = _row(cur, league, al, bo, CARD, None, "cancelled", REDRAWN)
        assert _results(cur, league, _comp(Y, CARD, "Al", "Bo")) == 0
        assert _match(cur, release)["status"] == "cancelled" and _match(cur, release)["metadata"] == REDRAWN
        assert _counted() == {"results_refused": 1}
        assert any(f"a re-drawn slot of ESPN {X} that was not re-opened" in m for m in _errors(caplog))

    def test_every_sweep_counts_it_again(self, cur):
        league = _league(cur)
        _row(cur, league, _fighter(cur, "Al"), _fighter(cur, "Bo"), CARD, None, "cancelled", {})
        for _ in range(2):
            _results(cur, league, _comp("555", CARD, "Al", "Bo"))
        assert _counted() == {"results_refused": 2}

    def test_the_results_sweep_itself_exits_3_after_committing_the_rest(self, dsn, monkeypatch):
        """fetch_upcoming.py --sport mma --results, end to end: ESPN stubbed at fetch_day, a real database."""
        conn = psycopg2.connect(**dsn)
        with conn.cursor(cursor_factory=RealDictCursor) as c:
            league = _league(c)
            refused = _row(c, league, _fighter(c, "Al"), _fighter(c, "Bo"), CARD, None, "cancelled", {})
        conn.commit()
        card = _card(EVENT, _comp("555", CARD, "Al", "Bo"), _comp("666", CARD, "Cy", "Di", winner="away"))
        today = date.today()
        monkeypatch.setattr(fu, "fetch_day", lambda cfg, slug, day: [card] if day == today else [])
        url = f"postgresql://{dsn['user']}@/{dsn['dbname']}?host={dsn['host']}"
        try:
            assert fu.main(["--sport", "mma", "--results", "--days-back", "1", "--database-url", url]) == 3
            with conn.cursor(cursor_factory=RealDictCursor) as c:
                assert _match(c, refused)["status"] == "cancelled"
                written = _match(c, _id_of(c, "Cy", "Di"))  # the rest of the sweep is committed
                assert (written["status"], written["away_score"]) == ("finished", 1)
        finally:
            conn.close()
        assert _counted() == {"results_refused": 1}

    def test_the_backfill_reports_it_as_identity_refused(self, dsn, tmp_path):
        conn = psycopg2.connect(**dsn)
        with conn.cursor(cursor_factory=RealDictCursor) as c:
            league = _league(c)
            _row(c, league, _fighter(c, "Al"), _fighter(c, "Bo"), CARD, None, "cancelled", {})
        conn.commit()
        try:
            result = bf.run(
                conn,
                "mma",
                [CARD.date()],
                events_by_slug={"ufc": [_card(EVENT, _comp("555", CARD, "Al", "Bo"))]},
                out_csv=tmp_path / "refused.csv",
                archive=tmp_path / "refused.jsonl.gz",
            )
        finally:
            conn.close()
        assert result["plan"]["identity_refused"] == 1 and result["plan"]["results"] == 0
        assert {k: result["plan"][k] for k in bf.WRITE_KEYS} == dict.fromkeys(bf.WRITE_KEYS, 0)

    @pytest.mark.parametrize("sport, league_args", [("soccer", ("E0", "Premier League", "England"))])
    def test_a_team_sports_refusal_stays_a_warning_with_no_count(self, cur, caplog, sport, league_args):
        cfg = fu.SPORT_CONFIGS[sport]
        league = str(fu.ensure_league(cur, cfg, *league_args))
        ids = []
        for name in ("Bastia", "Red Star"):
            cur.execute(
                "INSERT INTO teams (name, normalized_name, sport) VALUES (%s, %s, %s) RETURNING id::text AS id",
                (name, fu.normalize_team(name), sport),
            )
            ids.append(cur.fetchone()["id"])
        row = _row(cur, league, ids[0], ids[1], CARD, "747597", "cancelled", {})
        comp = {
            "id": "747597",
            "date": CARD.strftime("%Y-%m-%dT%H:%MZ"),
            "status": {"type": {"state": "post", "completed": True, "name": "STATUS_FULL_TIME", "detail": "FT"}},
            "competitors": [
                {"homeAway": "home", "team": {"displayName": "Bastia"}, "score": "0"},
                {"homeAway": "away", "team": {"displayName": "Red Star"}, "score": "0"},
            ],
        }
        with caplog.at_level(logging.WARNING):
            assert fu.record_results(cur, cfg, league, [{"id": "e", "competitions": [comp]}], "eng.1") == 0
        assert _match(cur, row)["status"] == "cancelled"
        assert _counted() == {} and fu.identity_exit_code(cfg) == 0
        left = [
            r for r in caplog.records if "the existing row is 'cancelled' but ESPN reports a final" in r.getMessage()
        ]
        assert [r.levelname for r in left] == ["WARNING"]
