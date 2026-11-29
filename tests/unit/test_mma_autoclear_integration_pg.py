"""The ESPN sweep's re-draw handling and the daily stale-bout clean-up, together,
against a real Postgres (a throwaway cluster built from
services/data-ingestion/db/migrations, one database per test from a template).

Each half has its own tests (test_fetch_upcoming_redraw_pg.py for the sweep,
test_mma_stale_bout_cleanup_pg.py for the tool). These run the two in the
order production runs them — fetch_upcoming's real handlers build every row,
then mma_stale_bout_cleanup.run reads what they left:

  * the 2026-11-07 churn with the fix live: the bout that was fought ends
    'finished' and is never the tool's business; the pairing that left the card
    is cancelled with ESPN's dropped-from-card proof and the tool deletes it —
    one day later, once a dump holds the row (the soak);
  * the state the old code left on prod (three rows 'cancelled' as re-drawn
    slots, one of them a fought bout): the tool flags all of them and writes
    nothing; one results sweep re-opens and finishes the fought bout and
    stamps the others; the tool then deletes the stamped rows whose fighters
    it can tell apart from their replacement opponents and holds the one it
    cannot, until a person acks it;
  * a re-drawn bout ESPN lists again OFF its slot (the other fighter order, or
    a moved kickoff) still forks a row — the known limit. The sweep logs it;
    the tool is what makes it loud: the released row is an anomaly every day.

Skipped where no Postgres server binaries are on PATH (initdb, pg_ctl).
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timedelta, timezone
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

_spec = importlib.util.spec_from_file_location(
    "mma_stale_bout_cleanup_integration_pg", SCRIPTS_DIR / "mma_stale_bout_cleanup.py"
)
msc = importlib.util.module_from_spec(_spec)
sys.modules["mma_stale_bout_cleanup_integration_pg"] = msc
_spec.loader.exec_module(msc)

fu, gcm, bp = msc.fu, msc.gc, msc.bp  # the sweep, the grader and the backup module the tool itself reads
MMA = fu.SPORT_CONFIGS["mma"]
NOW = datetime.now(timezone.utc).replace(second=0, microsecond=0)  # ESPN's dates carry minutes, not seconds
CARD = NOW - timedelta(days=10)  # the card's prelims, long past the tool's 96 h floor; its main card starts 3 h later
MAIN = CARD + timedelta(hours=3)
OLD = NOW - timedelta(days=3)  # an updated_at the first dump (5 h old) already holds
EVENT = "600061268"
X, Y = "401928114", "401933235"  # the competition id ESPN re-drew, and the one it gave the new pairing
DROP_PROOF = {"espn_status": fu.DROPPED_FROM_CARD, "status_source": "espn_scoreboard", "dropped_from_event": EVENT}
REDRAWN = {"season_type": "regular", "redrawn_espn_id": X}
LOG = "mma_stale_bout_cleanup"


@pytest.fixture(scope="module")
def cluster(tmp_path_factory):
    base = tmp_path_factory.mktemp("pg")
    data = base / "data"
    sock = Path(tempfile.mkdtemp(prefix="pgi", dir="/tmp"))  # a Unix socket path is limited to ~100 bytes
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


@pytest.fixture(autouse=True)
def espn(monkeypatch):
    """Every identity counter at 0, ESPN's core API never asked, no bucket and no Telegram in the environment."""

    def core(cfg, slug, event_id, comp_id):
        raise AssertionError(f"unexpected core API call for competition {comp_id}")

    monkeypatch.setattr(fu, "espn_core_result", core)
    for key in list(fu.IDENTITY_STATS):
        monkeypatch.setitem(fu.IDENTITY_STATS, key, 0)
    for name in ("BACKUP_S3_BUCKET", "BACKUP_S3_PREFIX", "BACKUP_S3_ENDPOINT_URL", "ENABLE_TELEGRAM_NOTIFICATIONS"):
        monkeypatch.delenv(name, raising=False)


# ── ESPN payloads (the shapes test_fetch_upcoming_redraw_pg.py uses) ───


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


def _card(*comps):
    return {"id": EVENT, "season": {"type": 2}, "competitions": list(comps)}


class World:
    """One database: the sweeps and the tool on one connection (each step commits, as each does in production),
    and a backup directory holding a 5-hour-old dump of it."""

    def __init__(self, dsn, tmp_path):
        self.conn = psycopg2.connect(**dsn)
        self.db = dsn["dbname"]
        self.backups = tmp_path / "backups"
        self.backups.mkdir()
        with self.cur() as cur:
            self.league = str(fu.ensure_league(cur, MMA, "UFC", "UFC", "USA"))
        self.conn.commit()
        self.dump(age_hours=5.0)

    def cur(self):
        return self.conn.cursor(cursor_factory=RealDictCursor)

    # -- the sweeps ---------------------------------------------------------------------------------------------
    def list(self, *comps) -> int:
        """One fixtures sweep that finds these competitions on the card, as fetch_all runs it."""
        events = [_card(*comps)]
        pair_index = fu.build_pair_index(MMA, events)
        with self.cur() as cur:
            n = sum(
                fu.process_event(cur, MMA, self.league, ev, pair_index=pair_index, league_slug="ufc") for ev in events
            )
        self.conn.commit()
        return n

    def results(self, *comps) -> int:
        """One results sweep over the card (every final, then the dropped-bout pass), as fetch_results_all and
        backfill_results run it."""
        with self.cur() as cur:
            n = fu.record_results(cur, MMA, self.league, [_card(*comps)], "ufc")
        self.conn.commit()
        return n

    # -- rows the OLD code left behind (hand-inserted; everything else is written by the handlers) ----------------
    def insert(self, query, *args) -> str:
        with self.cur() as cur:
            cur.execute(query + " RETURNING id::text AS id", args)
            new = cur.fetchone()["id"]
        self.conn.commit()
        return new

    def fighter(self, who) -> str:
        name, athlete = who if isinstance(who, tuple) else (who, None)
        return self.insert(
            "INSERT INTO teams (name, normalized_name, sport, external_ids) VALUES (%s, %s, 'mma', %s::jsonb)",
            name,
            fu.normalize_team(name),
            json.dumps({"espn": athlete} if athlete else {}),
        )

    def row(self, home_id, away_id, kickoff, espn=None, status="scheduled", metadata=None) -> str:
        return self.insert(
            "INSERT INTO matches (league_id, home_team_id, away_team_id, match_date, status, season, external_ids, "
            "metadata, updated_at) VALUES (%s, %s, %s, %s, %s, '2026', %s::jsonb, %s::jsonb, %s)",
            self.league,
            home_id,
            away_id,
            kickoff,
            status,
            json.dumps({"espn": espn} if espn else {}),
            json.dumps(metadata or {}),
            OLD,
        )

    def prediction(self, match_id) -> str:
        return self.insert(
            "INSERT INTO predictions (match_id, model_name, model_version, prediction_type, predicted_outcome, "
            "confidence, probabilities, created_at) VALUES (%s, 'ensemble_mma_ml', 'v1', 'moneyline', 'home', 0.6, "
            '\'{"home": 0.6, "away": 0.4}\'::jsonb, %s)',
            match_id,
            CARD - timedelta(days=3),
        )

    def rec(self, prediction_id, match_id) -> str:
        return self.insert(
            "INSERT INTO betting_recommendations (prediction_id, match_id, bet_type, selection, "
            "odds_at_recommendation, bookmaker, recommended_stake, status, created_at) "
            "VALUES (%s, %s, 'moneyline', 'home', 3.0000, 'b', 10.00, 'pending', %s)",
            prediction_id,
            match_id,
            CARD - timedelta(days=2),
        )

    # -- the backup the tool rests on ---------------------------------------------------------------------------
    def dump(self, age_hours=0.0) -> Path:
        """A dump file of this database named for `age_hours` ago (the tool reads the name's stamp, never the
        file). age_hours=0: one taken now, strictly after everything written so far — the stamp is to the second
        and a row is only 'in the dump' when its updated_at is before it."""
        if not age_hours:
            time.sleep(1.05)
        stamp = (datetime.now(timezone.utc) - timedelta(hours=age_hours)).strftime(bp.DUMP_STAMP_FORMAT)
        path = self.backups / f"{self.db}-{stamp}.dump"
        path.write_bytes(b"PGDMP not really")
        return path

    # -- the tool -----------------------------------------------------------------------------------------------
    def clean(self, apply=True, acks=None) -> "msc.Outcome":
        return msc.run(self.conn, msc.Options(apply=apply, backup_dir=self.backups), acks)

    # -- reads --------------------------------------------------------------------------------------------------
    def q(self, query, *args) -> list[dict]:
        with self.cur() as cur:
            cur.execute(query, args)
            rows = [dict(r) for r in cur.fetchall()]
        self.conn.rollback()
        return rows

    def id_of(self, home: str, away: str, kickoff=None) -> str:
        """The one row of the ordered pair (by fighter name), at `kickoff` when two rows hold the pair."""
        rows = self.q(
            "SELECT m.id::text AS id FROM matches m JOIN teams th ON th.id = m.home_team_id "
            "JOIN teams ta ON ta.id = m.away_team_id WHERE th.name = %s AND ta.name = %s "
            "AND (%s::timestamptz IS NULL OR m.match_date = %s::timestamptz)",
            home,
            away,
            kickoff,
            kickoff,
        )
        assert len(rows) == 1, f"{len(rows)} rows for {home} v {away}"
        return rows[0]["id"]

    def match(self, match_id) -> dict | None:
        rows = self.q(
            "SELECT status, home_score, away_score, external_ids, metadata FROM matches WHERE id = %s", match_id
        )
        return rows[0] if rows else None

    def fingerprint(self) -> str:
        """Everything the tool could touch, as text: any write at all changes it."""
        tables = ("matches", "predictions", "betting_recommendations", "betting_history", "odds", "teams")
        return json.dumps([self.q(f"SELECT * FROM {t} ORDER BY id") for t in tables], sort_keys=True, default=str)

    def archives(self) -> list[Path]:
        return sorted(p for p in self.backups.iterdir() if p.name.startswith("mma_stale_bout_cleanup_"))


@pytest.fixture
def w(dsn, tmp_path):
    world = World(dsn, tmp_path)
    yield world
    world.conn.rollback()
    world.conn.close()


def decisions(out) -> dict[str, tuple[str, str]]:
    return {p.facts.id: (p.decision.action, p.decision.reason) for p in out.plan}


def archived(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def errors(caplog, logger=None) -> list[str]:
    return [
        r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR and (logger is None or r.name == logger)
    ]


# The fighters of the incident (ESPN athlete ids as the 2026-11-07 scoreboard carries them; Brennan was not on it,
# his id here is made up) and one bout that stays on the card throughout.
BRENNAN, BASHI, CALDERON = ("Lucas Brennan", "4400001"), ("Austin Bashi", "5120304"), ("Carlos Calderon", "5125484")
SUAREZ, JANDIROBA = ("Tatiana Suarez", "4020435"), ("Virna Jandiroba", "4289516")
HEADLINER = "401928111"
FINALS = (_comp(Y, CARD, BASHI, CALDERON, winner="home"), _comp(HEADLINER, MAIN, SUAREZ, JANDIROBA, winner="away"))


# ── the churn with the fix live, then the clean-up ────────────────────


def test_the_churn_ends_with_the_fought_bout_finished_and_the_dropped_pairing_cleared_a_day_later(w, caplog):
    """P = Brennan v Bashi under X; X lists Q = Bashi v Calderon; X lists P again; P leaves the card and Q is
    listed under a new id Y; the card finishes with Q fought. Then the daily clean-up."""
    headliner = _pre(HEADLINER, MAIN, SUAREZ, JANDIROBA)
    assert w.list(_pre(X, CARD, BRENNAN, BASHI), headliner) == 2
    p = w.id_of("Lucas Brennan", "Austin Bashi")
    w.list(_pre(X, CARD, BASHI, CALDERON), headliner)
    q = w.id_of("Austin Bashi", "Carlos Calderon")
    prediction = w.prediction(q)  # the pre-fight prediction, on the bout that will be fought
    w.list(_pre(X, CARD, BRENNAN, BASHI), headliner)
    w.list(_pre(Y, CARD, BASHI, CALDERON), headliner)
    assert (w.match(p)["status"], w.match(q)["status"]) == ("scheduled", "scheduled")
    assert w.match(q)["external_ids"] == {"espn": Y}

    # No result yet, ten days on (a card ESPN never finished, or a sweep that did not run): nothing here is junk
    # the tool may clear. All three rows are reported, every day, and nothing is written.
    before = w.fingerprint()
    out = w.clean()
    assert out.code == msc.EXIT_ANOMALY and (out.deleted, out.retired) == (0, 0)
    assert set(decisions(out).values()) == {(msc.ANOMALY, "scheduled_no_result")} and len(out.plan) == 3
    assert w.fingerprint() == before and w.archives() == []

    # Fight night: Q is fought under Y; P is on no card.
    caplog.clear()
    assert w.results(*FINALS) == 2
    assert errors(caplog) == [] and not any(fu.IDENTITY_STATS.values())
    fought = w.match(q)
    assert (fought["status"], fought["home_score"], fought["away_score"]) == ("finished", 1, 0)
    reopened = {"season_type": "regular", fu.REOPENED_KEY: X}
    dropped = w.match(p)
    assert (dropped["status"], dropped["external_ids"]) == ("cancelled", {})
    assert dropped["metadata"] == {**reopened, **DROP_PROOF, "cancelled_espn_id": X}

    # The same day: P carries ESPN's proof, but no dump holds the row as it now is. It waits; nothing is written.
    before = w.fingerprint()
    out = w.clean()
    assert out.code == msc.EXIT_OK and decisions(out) == {p: (msc.WAIT, msc.REASON_SOAK)}
    assert w.fingerprint() == before and w.archives() == []

    # The next day's run, after the nightly dump: P is deleted. Q was never the tool's to look at.
    w.dump()
    out = w.clean()
    assert out.code == msc.EXIT_OK and (out.deleted, out.retired) == (1, 0)
    assert decisions(out) == {p: (msc.DELETE, msc.REASON_DROPPED)}
    assert w.match(p) is None
    assert w.match(q) == fought
    assert w.q("SELECT actual_outcome, is_correct FROM predictions WHERE id = %s", prediction) == [
        {"actual_outcome": "home", "is_correct": True}
    ]
    assert w.q("SELECT count(*) AS n FROM matches") == [{"n": 2}]  # the fought bout and the headliner
    (archive,) = w.archives()
    assert archive == out.archive and archive.name.endswith(".jsonl.gz")
    assert [(r["table"], r["action"], r["row"]["id"]) for r in archived(archive)] == [("matches", msc.DELETE, p)]

    # And the day after that there is nothing left to say.
    out = w.clean()
    assert out.code == msc.EXIT_OK and out.plan == [] and len(w.archives()) == 1
    assert errors(caplog, LOG) == []


def test_a_slot_drawn_back_and_forth_ends_with_the_fought_bout_finished_and_the_other_cleared(w, caplog):
    """X lists P, then Q, then P, then Q again: P is released, re-opened and released a second time, so it ends
    as a release that was once re-opened (both markers on it). The card finishes with Q fought under X itself.
    The finished card stamps P as never fought; the clean-up then deletes it."""
    headliner = _pre(HEADLINER, MAIN, SUAREZ, JANDIROBA)
    for pairing in ((BRENNAN, BASHI), (BASHI, CALDERON), (BRENNAN, BASHI), (BASHI, CALDERON)):
        w.list(_pre(X, CARD, *pairing), headliner)
    p, q = w.id_of("Lucas Brennan", "Austin Bashi"), w.id_of("Austin Bashi", "Carlos Calderon")
    released_again = {"season_type": "regular", fu.REOPENED_KEY: X, "redrawn_espn_id": X}
    off, on = w.match(p), w.match(q)
    assert (off["status"], off["external_ids"], off["metadata"]) == ("cancelled", {}, released_again)
    assert (on["status"], on["external_ids"]) == ("scheduled", {"espn": X})
    assert on["metadata"] == {"season_type": "regular", fu.REOPENED_KEY: X}

    caplog.clear()
    assert w.results(_comp(X, CARD, BASHI, CALDERON, winner="away"), FINALS[1]) == 2
    assert errors(caplog) == [] and not any(fu.IDENTITY_STATS.values())
    fought = w.match(q)
    assert (fought["status"], fought["home_score"], fought["away_score"]) == ("finished", 0, 1)
    stamped = w.match(p)
    assert (stamped["status"], stamped["external_ids"]) == ("cancelled", {})
    assert stamped["metadata"] == {**released_again, **DROP_PROOF}  # the release's own marker is kept

    w.dump()
    out = w.clean()
    assert out.code == msc.EXIT_OK and decisions(out) == {p: (msc.DELETE, msc.REASON_DROPPED)}
    assert w.match(p) is None and w.match(q) == fought
    assert w.q("SELECT count(*) AS n FROM matches") == [{"n": 2}]
    assert errors(caplog, LOG) == []


# ── the state the old code left, repaired by a sweep, then the clean-up ─


BRADY, BONFIM, MORALES = ("Sean Brady", "4350812"), ("Gabriel Bonfim", "4700001"), ("Michael Morales", "4830001")
LEE, TONY_RAY, ANTHONY_RAY = ("Kevin Lee", "3090001"), ("Tony Ray", "5000001"), "Anthony Ray"  # the last: no id


class TestTheStateTheOldCodeLeft:
    """Prod on 2026-11-28, with one more row than it really held: Q 'cancelled' as a re-drawn slot while holding
    the new id, the pre-fight prediction and a rec the grader voided; P 'cancelled' as a re-drawn slot still
    holding X; R (Brady v Bonfim) re-drawn out of the main card, Brady then fighting a replacement ESPN gives an
    athlete id for; and S (Lee v Tony Ray), Lee then fighting an 'Anthony Ray' ESPN gives NO athlete id for — who
    may be Tony Ray under a second spelling, in which case S was fought."""

    FINALS = (
        *FINALS,
        _comp("401911641", MAIN, BRADY, MORALES, winner="home"),
        _comp("401911650", CARD, LEE, ANTHONY_RAY, winner="away"),
    )

    def _world(self, w) -> dict[str, str]:
        f = {
            who[0] if isinstance(who, tuple) else who: w.fighter(who)
            for who in (BRENNAN, BASHI, CALDERON, SUAREZ, JANDIROBA, BRADY, BONFIM, MORALES, LEE, TONY_RAY)
        }
        f["Anthony Ray"] = w.fighter(ANTHONY_RAY)
        redrawn = {"season_type": "regular"}
        ids = {
            "q": w.row(f["Austin Bashi"], f["Carlos Calderon"], CARD, Y, "cancelled", REDRAWN),
            "p": w.row(f["Lucas Brennan"], f["Austin Bashi"], CARD, X, "cancelled", REDRAWN),
            "r": w.row(
                f["Sean Brady"],
                f["Gabriel Bonfim"],
                MAIN,
                None,
                "cancelled",
                {**redrawn, "redrawn_espn_id": "401911641"},
            ),
            "s": w.row(
                f["Kevin Lee"], f["Tony Ray"], CARD, None, "cancelled", {**redrawn, "redrawn_espn_id": "401911650"}
            ),
            "headliner": w.row(f["Tatiana Suarez"], f["Virna Jandiroba"], MAIN, HEADLINER),
        }
        ids["prediction"] = w.prediction(ids["q"])
        ids["rec"] = w.rec(ids["prediction"], ids["q"])
        with w.cur() as cur:  # the grader voided the rec 72 h after the kickoff of the 'cancelled' row, as on prod
            assert gcm.void_recs_on_cancelled_matches(cur) == (1, 0)
        w.conn.commit()
        return ids

    def test_before_the_repair_every_redrawn_row_is_flagged_and_nothing_is_written(self, w, caplog):
        ids = self._world(w)
        before = w.fingerprint()
        out = w.clean()
        assert out.code == msc.EXIT_ANOMALY and (out.deleted, out.retired) == (0, 0)
        got = decisions(out)
        # The fought bout among them: a voided rec filed on a row that carries no proof it was never fought is
        # no reason to call the row a keeper — it is the row a person most needs to hear about.
        assert {k: got[ids[k]] for k in ("q", "p", "r", "s")} == dict.fromkeys(
            ("q", "p", "r", "s"), (msc.ANOMALY, "redrawn_unproven")
        )
        assert got[ids["headliner"]] == (msc.ANOMALY, "scheduled_no_result")
        flagged = [m for m in errors(caplog, LOG) if "ANOMALY redrawn_unproven" in m]
        assert len(flagged) == 4 and all("backfill_results.py --sport mma" in m for m in flagged)
        assert w.fingerprint() == before and w.archives() == []

    def test_one_results_sweep_repairs_it_and_the_clean_up_clears_what_espn_proved(self, w, caplog):
        ids = self._world(w)
        recs_before = w.q("SELECT * FROM betting_recommendations ORDER BY id")
        assert w.results(*self.FINALS) == 4
        assert not any(fu.IDENTITY_STATS.values())
        assert errors(caplog) == []

        # The sweep: the fought bout is re-opened and finished; the three that were not are stamped as dropped.
        fought = w.match(ids["q"])
        assert (fought["status"], fought["home_score"], fought["away_score"]) == ("finished", 1, 0)
        assert fought["external_ids"] == {"espn": Y} and fought["metadata"][fu.REOPENED_KEY] == X
        assert w.q("SELECT actual_outcome, is_correct FROM predictions WHERE id = %s", ids["prediction"]) == [
            {"actual_outcome": "home", "is_correct": True}
        ]
        for key, old_id in (("p", X), ("r", "401911641"), ("s", "401911650")):
            row = w.match(ids[key])
            assert (row["status"], row["external_ids"]) == ("cancelled", {})
            assert {k: row["metadata"][k] for k in DROP_PROOF} == DROP_PROOF
            assert row["metadata"]["redrawn_espn_id"] == old_id

        # The same day the stamps are newer than any dump: P and R wait, S is held for a person (exit 3).
        out = w.clean()
        assert out.code == msc.EXIT_ANOMALY and (out.deleted, out.retired) == (0, 0)
        assert decisions(out) == {
            ids["p"]: (msc.WAIT, msc.REASON_SOAK),
            ids["r"]: (msc.WAIT, msc.REASON_SOAK),
            ids["s"]: (msc.ANOMALY, "possible_second_spelling"),
        }

        # After the nightly dump: P (its fighter's new opponent has another athlete id) and R (likewise) are
        # deleted. S is not: ESPN gave no id for 'Anthony Ray', so the pair-changed proof cannot rule out that
        # Lee v Tony Ray was fought under a second spelling. The safe deletes commit; the run still exits 3.
        w.dump()
        caplog.clear()
        out = w.clean()
        assert out.code == msc.EXIT_ANOMALY and (out.deleted, out.retired) == (2, 0)
        assert w.match(ids["p"]) is None and w.match(ids["r"]) is None
        assert w.match(ids["s"])["status"] == "cancelled" and w.match(ids["q"]) == fought
        (held,) = [m for m in errors(caplog, LOG) if "ANOMALY" in m]
        assert ids["s"] in held and "possible_second_spelling" in held and "merge_mma_fighters.py" in held
        (archive,) = w.archives()
        assert sorted(r["row"]["id"] for r in archived(archive) if r["table"] == "matches") == sorted(
            [ids["p"], ids["r"]]
        )

        # A person reviews S (a real replacement opponent) and acks it: the daily run is quiet again.
        ack = {ids["s"]: msc.Ack(ids["s"], "possible_second_spelling", "ESPN lists Anthony Ray as a late replacement")}
        out = w.clean(acks=ack)
        assert out.code == msc.EXIT_OK and decisions(out) == {ids["s"]: (msc.KEEP, msc.REASON_ACKED)}

        # No rec was touched by any of it: the voided rec stays void on the bout that turned out fought.
        assert w.q("SELECT * FROM betting_recommendations ORDER BY id") == recs_before
        assert w.q("SELECT status, profit_loss FROM betting_recommendations WHERE id = %s", ids["rec"]) == [
            {"status": "void", "profit_loss": Decimal("0.00")}
        ]


# ── the known limit is loud because of the tool ───────────────────────


@pytest.mark.parametrize(
    "sides, when, reason",
    [(("Bo", "Al"), CARD, "pair_row_nearby"), (("Al", "Bo"), CARD + timedelta(hours=2), "unpinned_duplicate")],
    ids=["the other way round", "at a moved kickoff"],
)
def test_a_release_espn_lists_again_off_its_slot_is_an_anomaly_every_day(w, caplog, sides, when, reason):
    """Al v Bo is re-drawn out of its slot (X now lists Al v Cy), then listed again under a new id in the other
    fighter order, or at another kickoff: nothing resolves to the released row, a new row takes the listing and
    the result. The sweep only logs that 'a result missed its row'; no exit code carries it. The clean-up does:
    the released row is never deleted (its bout WAS fought, on the fork) and is reported until a person acts."""
    w.list(_pre(X, CARD, "Al", "Bo"))
    w.list(_pre(X, CARD, "Al", "Cy"))
    released = w.id_of("Al", "Bo")
    assert w.match(released)["metadata"] == REDRAWN
    w.list(_pre("555", when, *sides), _pre(X, CARD, "Al", "Cy"))
    fork = w.id_of(*sides, kickoff=when)
    assert fork != released
    assert w.results(_comp("555", when, *sides), _comp(X, CARD, "Al", "Cy")) == 2
    assert w.match(fork)["status"] == "finished"
    left = w.match(released)
    assert (left["status"], left["metadata"]) == ("cancelled", REDRAWN)  # not re-opened, not stamped
    assert any(f"mma row {released}" in m and "a result missed its row" in m for m in errors(caplog))
    assert not any(fu.IDENTITY_STATS.values())  # the sweep itself exits 0

    w.dump()
    for _ in range(2):  # today and tomorrow
        caplog.clear()
        before = w.fingerprint()
        out = w.clean()
        assert out.code == msc.EXIT_ANOMALY and (out.deleted, out.retired) == (0, 0)
        assert decisions(out) == {released: (msc.ANOMALY, reason)}
        assert any(released in m and reason in m for m in errors(caplog, LOG))
        assert w.fingerprint() == before and w.archives() == []
