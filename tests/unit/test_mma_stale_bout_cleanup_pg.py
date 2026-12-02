"""scripts/mma_stale_bout_cleanup.py against a real Postgres (a throwaway cluster
built from services/data-ingestion/db/migrations, one database per test):

  * every class end to end: a bout fetch_upcoming.cancel_dropped_bouts
    cancelled is deleted with everything the foreign keys take, archived
    first; a rec-pinned duplicate of a finished bout is retired by label and
    nothing else about it, its rec or its prices changes; a row a rec is
    filed on, a retired duplicate and an acknowledged row are kept; every
    anomaly reason is reached through the real facts SQL and nothing is
    written for it;
  * the prod-shaped 17 rows of 2026-11-28 (DELETE 7 / RETIRE 6 / KEEP 1 /
    ANOMALY 3, exit 3) and both orders of the 11-07 results backfill;
  * a dry run writes nothing and reads in a READ ONLY transaction;
  * each guard of the two write statements on its own: the statement refuses
    the row, and the same statement without that one guard would write it;
  * each gate of the write transaction on its own, the catalog rule, drift
    between the plan and the lock, the caps, the backup precondition, the
    soak, the archive (before the first write, exclusive, complete against
    this database's foreign-key catalog, .pending -> final / .rolledback),
    REPEATABLE READ (commits by another session between the before-counts and
    the gates do not fail it; a concurrent update is a serialization failure),
    the lock timeout, and an idempotent re-run.

DROPPED rows are made by running cancel_dropped_bouts on a finished card, so
the delete proof under test is the shape that code writes; only the
prod-shaped scenario inserts rows as prod holds them.

Skipped where no Postgres server binaries are on PATH (initdb, pg_ctl). Run
with TZ=UTC, as CI and prod are.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

psycopg2 = pytest.importorskip("psycopg2")
from psycopg2 import errors as pg_errors  # noqa: E402
from psycopg2.extras import RealDictCursor  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO / "scripts"
MIGRATIONS = REPO / "services" / "data-ingestion" / "db" / "migrations"

pytestmark = pytest.mark.skipif(
    not (shutil.which("initdb") and shutil.which("pg_ctl")), reason="no Postgres server binaries on PATH"
)

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

_spec = importlib.util.spec_from_file_location("mma_stale_bout_cleanup_pg", SCRIPTS_DIR / "mma_stale_bout_cleanup.py")
msc = importlib.util.module_from_spec(_spec)
sys.modules["mma_stale_bout_cleanup_pg"] = msc
_spec.loader.exec_module(msc)

fu, gcm, bp, rsr = msc.fu, msc.gc, msc.bp, msc.rsr  # the modules the tool itself reads
import repair_fixture_orphans as rfo  # noqa: E402 - the operator tool two remedies name: what does IT plan?

MMA = fu.SPORT_CONFIGS["mma"]
NOW = datetime.now(timezone.utc).replace(second=0, microsecond=0)  # ESPN's dates carry minutes, not seconds
CARD = NOW - timedelta(days=10)
OLD = NOW - timedelta(days=3)  # an updated_at the newest dump (5 h old) already holds
LOG = "mma_stale_bout_cleanup"


@pytest.fixture(scope="module")
def cluster(tmp_path_factory):
    base = tmp_path_factory.mktemp("pg")
    data = base / "data"
    sock = Path(tempfile.mkdtemp(prefix="pgs", dir="/tmp"))  # a Unix socket path is limited to ~100 bytes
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
def conn(dsn):
    c = psycopg2.connect(**dsn)
    yield c
    c.rollback()
    c.close()


# ── ESPN payloads (the shapes fetch_upcoming reads) ───────────────────


def _comp(comp_id, when, home, away, winner="home", state="post", name="STATUS_FINAL"):
    def side(n, won):
        return {"athlete": {"displayName": n}, "winner": won}

    return {
        "id": comp_id,
        "date": when.strftime("%Y-%m-%dT%H:%MZ"),
        "status": {"type": {"state": state, "completed": state == "post", "name": name, "detail": "Final"}},
        "competitors": [side(home, winner == "home"), side(away, winner == "away")],
    }


def _card(event_id, *comps):
    return {"id": event_id, "season": {"type": 2}, "competitions": list(comps)}


# ── one throwaway database ────────────────────────────────────────────


class World:
    """A UFC league, fighters by name (each with an ESPN athlete id unless told otherwise), a backup directory
    with a 5-hour-old dump of this database, and the helpers the tests build rows with. Every helper commits."""

    def __init__(self, conn, dsn, tmp_path):
        self.conn, self.dsn, self.db = conn, dsn, dsn["dbname"]
        self.backups = tmp_path / "backups"
        self.backups.mkdir()
        self.f: dict[str, str] = {}
        self._athlete = 9000
        with self.cur() as cur:
            self.league = str(fu.ensure_league(cur, MMA, "UFC", "UFC", "USA"))
        conn.commit()
        self.dump()

    def cur(self):
        return self.conn.cursor(cursor_factory=RealDictCursor)

    # -- writes ---------------------------------------------------------------------------------------------------
    def exec(self, query, *args):
        with self.cur() as cur:
            cur.execute(query, args)
        self.conn.commit()

    def quiet(self, query, *args):
        """A change that does not move updated_at (the BEFORE UPDATE trigger is off for this one transaction)."""
        with self.cur() as cur:
            cur.execute("SET LOCAL session_replication_role = replica")
            cur.execute(query, args)
        self.conn.commit()

    def insert(self, query, *args) -> str:
        with self.cur() as cur:
            cur.execute(query + " RETURNING id::text AS id", args)
            new = cur.fetchone()["id"]
        self.conn.commit()
        return new

    def fighter(self, name, espn="auto") -> str:
        if name not in self.f:
            if espn == "auto":
                self._athlete += 1
                espn = str(self._athlete)
            self.f[name] = self.insert(
                "INSERT INTO teams (name, normalized_name, sport, external_ids) VALUES (%s, %s, 'mma', %s::jsonb)",
                name,
                fu.normalize_team(name),
                json.dumps({"espn": espn} if espn else {}),
            )
        return self.f[name]

    def row(self, home, away, kickoff=CARD, status="scheduled", espn=None, metadata=None, scores=(None, None), **kw):
        """A matches row; home / away are fighter names (created on first use)."""
        return self.insert(
            "INSERT INTO matches (league_id, home_team_id, away_team_id, match_date, status, season, external_ids, "
            "metadata, home_score, away_score, updated_at) "
            "VALUES (%s, %s, %s, %s, %s, '2026', %s::jsonb, %s::jsonb, %s, %s, %s)",
            kw.get("league", self.league),
            self.fighter(home),
            self.fighter(away),
            kickoff,
            status,
            json.dumps({"espn": espn} if espn else {}),
            json.dumps(metadata or {}),
            scores[0],
            scores[1],
            kw.get("updated_at", OLD),
        )

    def finished(self, home, away, kickoff=CARD, scores=(1, 0), **kw):
        return self.row(home, away, kickoff, status="finished", scores=scores, **kw)

    def prediction(self, match_id, version="v1") -> str:
        return self.insert(
            "INSERT INTO predictions (match_id, model_name, model_version, prediction_type, predicted_outcome, "
            "confidence, probabilities, created_at) VALUES (%s, 'ensemble_mma_ml', %s, 'moneyline', 'home', 0.6, "
            "'{\"home\": 0.6, \"away\": 0.4}'::jsonb, NOW() - interval '30 days')",
            match_id,
            version,
        )

    def rec(self, prediction_id, match_id, status="lost") -> str:
        settled = status not in ("pending", "placed")
        return self.insert(
            "INSERT INTO betting_recommendations (prediction_id, match_id, bet_type, selection, "
            "odds_at_recommendation, bookmaker, recommended_stake, status, actual_result, profit_loss, settled_at, "
            "created_at) VALUES (%s, %s, 'moneyline', 'home', 2.1, 'BetUS', 10, %s, %s, %s, %s, "
            "NOW() - interval '20 days')",
            prediction_id,
            match_id,
            status,
            status if settled else None,
            -10 if status == "lost" else 0 if settled else None,
            NOW - timedelta(days=5) if settled else None,
        )

    def history(self, match_id) -> str:
        return self.insert(
            "INSERT INTO betting_history (match_id, bookmaker, bet_type, selection, odds, stake) "
            "VALUES (%s, 'BetUS', 'moneyline', 'home', 2.1, 10)",
            match_id,
        )

    def odds(self, match_id, n=1):
        self.exec(
            "INSERT INTO odds (match_id, bookmaker, market_type, selection, odds_decimal) "
            "SELECT %s, 'book' || g, 'moneyline', 'home', 1.9 FROM generate_series(1, %s) g",
            match_id,
            n,
        )

    def snapshots(self, match_id, n=1):
        self.exec(
            "INSERT INTO odds_snapshots (match_id, bookmaker, market_type, selection, odds_decimal, captured_at) "
            "SELECT %s, 'book', 'moneyline', 'home', 1.9, NOW() - (g || ' hours')::interval "
            "FROM generate_series(1, %s) g",
            match_id,
            n,
        )

    def features(self, match_id, n=1):
        self.exec(
            "INSERT INTO features_cache (match_id, feature_set, features, feature_version) "
            "SELECT %s, 'mma_baseline', '{\"reach_diff\": 3}'::jsonb, 'v' || g FROM generate_series(1, %s) g",
            match_id,
            n,
        )

    def drop(self, *bouts, on_card=(("Cy", "Di"),), event="600", kickoff=CARD, age=True) -> list[str]:
        """Bouts ESPN dropped from a finished card, cancelled by fetch_upcoming.cancel_dropped_bouts itself: the
        delete proof under test is the shape that code writes. A bout is (home, away) or (home, away, ESPN
        competition id); `on_card` is what the finished card lists instead. Returns the rows' ids, aged past
        the dump unless age=False (cancelled just now)."""
        for pair in (*bouts, *on_card):
            for name in pair[:2]:
                self.fighter(name)  # every side of the card resolves to a fighter row
        ids = [self.row(b[0], b[1], kickoff, espn=b[2] if len(b) > 2 else None) for b in bouts]
        card = _card(event, *[_comp(str(7000 + i), kickoff, h, a) for i, (h, a) in enumerate(on_card)])
        with self.cur() as cur:
            assert fu.cancel_dropped_bouts(cur, MMA, self.league, [card]) == len(bouts)
        self.conn.commit()
        if age:
            self.age(*ids)
        return ids

    def age(self, *ids, to=OLD):
        self.quiet("UPDATE matches SET updated_at = %s WHERE id = ANY(%s::uuid[])", to, list(ids))

    def fork(self, home="Ri", away="Kl", hours=3.0, status="scheduled", rec="lost", twin_scores=(0, 1), **kw) -> dict:
        """A stale duplicate of a finished bout, pinned the way prod's six are: the fork holds the prediction one
        settled rec references, and that rec is filed on the finished twin. rec=None: no rec at all."""
        out = {"twin": self.finished(home, away, CARD + timedelta(hours=hours), scores=twin_scores, **kw)}
        out["fork"] = self.row(home, away, CARD, status=status)
        if rec is not None:
            out["prediction"] = self.prediction(out["fork"])
            out["rec"] = self.rec(out["prediction"], out["twin"], rec)
        return out

    def dump(self, age_hours=5.0, db=None) -> Path:
        stamp = (datetime.now(timezone.utc) - timedelta(hours=age_hours)).strftime(bp.DUMP_STAMP_FORMAT)
        path = self.backups / f"{db or self.db}-{stamp}.dump"
        path.write_bytes(b"PGDMP not really")
        return path

    # -- the tool -------------------------------------------------------------------------------------------------
    def run(self, apply=False, acks=None, before_write=None, **kw) -> "msc.Outcome":
        opts = msc.Options(apply=apply, backup_dir=kw.pop("backup_dir", self.backups), **kw)
        return msc.run(self.conn, opts, acks, before_write=before_write)

    # -- reads ----------------------------------------------------------------------------------------------------
    def q(self, query, *args) -> list[dict]:
        with self.cur() as cur:
            cur.execute(query, args)
            rows = [dict(r) for r in cur.fetchall()]
        self.conn.rollback()
        return rows

    def one(self, query, *args) -> dict:
        (row,) = self.q(query, *args)
        return row

    def match(self, match_id) -> dict | None:
        rows = self.q("SELECT status, metadata, external_ids, updated_at FROM matches WHERE id = %s", match_id)
        return rows[0] if rows else None

    def children(self, match_id) -> dict[str, int]:
        return {
            t: self.one(f"SELECT count(*) AS n FROM {t} WHERE match_id = %s", match_id)["n"]
            for t in ("predictions", "odds", "odds_snapshots", "features_cache")
        }

    def fingerprint(self) -> str:
        """Everything the tool could touch, as text: any write at all changes it."""
        out = []
        for table in (
            "matches",
            "predictions",
            "betting_recommendations",
            "betting_history",
            "odds",
            "odds_snapshots",
            "features_cache",
            "teams",
        ):
            out.append(self.q(f"SELECT * FROM {table} ORDER BY id"))
        return json.dumps(out, sort_keys=True, default=str)

    def archives(self) -> list[str]:
        if not self.backups.is_dir():
            return []
        return sorted(p.name for p in self.backups.iterdir() if p.name.startswith("mma_stale_bout_cleanup_"))


@pytest.fixture
def w(conn, dsn, tmp_path, monkeypatch):
    for name in ("BACKUP_S3_BUCKET", "BACKUP_S3_PREFIX", "BACKUP_S3_ENDPOINT_URL", "ENABLE_TELEGRAM_NOTIFICATIONS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_MAX_ATTEMPTS", "2")  # the tool defaults it for its B2 call; keep that inside the test
    return World(conn, dsn, tmp_path)


def counts(out) -> dict[str, int]:
    return msc.summarize(out.plan)


def decision(out, match_id) -> tuple[str, str]:
    (p,) = [p for p in out.plan if p.facts.id == match_id]
    return p.decision.action, p.decision.reason


def read_archive(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def plan(**kw) -> dict[str, int]:
    return {**dict.fromkeys(msc.PLAN_KEYS, 0), **kw}


def tool_log(caplog, level=logging.WARNING) -> list[str]:
    """The tool's own log lines at `level` or above (the sweeps the helpers run log too)."""
    return [r.getMessage() for r in caplog.records if r.name == LOG and r.levelno >= level]


# ── DELETE, end to end ────────────────────────────────────────────────


def test_a_dropped_bout_is_deleted_with_everything_it_takes_archived_first(w, caplog):
    (d,) = w.drop(("Al", "Bo", "111"))
    bystander = w.finished("Ed", "Fy", CARD + timedelta(days=1))
    for version in ("v1", "v2"):
        w.prediction(d, version)
    w.odds(d, 2)
    w.snapshots(d, 3)
    w.features(d)
    w.odds(bystander, 1)
    row = w.match(d)
    assert (
        row["status"] == "cancelled" and row["external_ids"] == {} and fu.espn_cancelled("cancelled", row["metadata"])
    )
    assert row["metadata"] == {
        "espn_status": fu.DROPPED_FROM_CARD,
        "status_source": "espn_scoreboard",
        "dropped_from_event": "600",
        "cancelled_espn_id": "111",
    }
    before = w.fingerprint()

    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run()
    assert out.code == 0 and counts(out) == plan(delete=1) and decision(out, d) == ("DELETE", "dropped_from_card")
    assert w.fingerprint() == before and w.archives() == []  # the dry run wrote nothing, anywhere
    assert f"ROW {d} Al v Bo {CARD:%Y-%m-%dT%H:%MZ} cancelled -> DELETE dropped_from_card" in caplog.text
    assert "BACKUP ok: " in caplog.text and "DRY-RUN: nothing written" in caplog.text
    caplog.clear()

    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True)
    assert out.code == 0 and (out.deleted, out.retired) == (1, 0)
    assert w.match(d) is None and w.children(d) == dict.fromkeys(w.children(d), 0)
    assert w.match(bystander)["status"] == "finished" and w.children(bystander)["odds"] == 1
    assert len(w.q("SELECT 1 FROM teams")) == 6  # no fighter row is ever touched
    assert w.archives() == [out.archive.name] and out.archive.name.endswith(".jsonl.gz")
    lines = read_archive(out.archive)
    assert [ln["table"] for ln in lines] == ["matches"] + ["features_cache"] + ["odds"] * 2 + ["odds_snapshots"] * 3 + [
        "predictions"
    ] * 2
    head = lines[0]
    assert (head["action"], head["reason"], head["twin_id"]) == ("DELETE", "dropped_from_card", None)
    assert head["prices"] == {"odds": 2, "odds_snapshots": 3}
    assert (
        head["row"]["id"] == d and head["row"]["status"] == "cancelled" and head["row"]["metadata"] == row["metadata"]
    )
    assert head["row"]["home_team_id"] == w.f["Al"] and "created_at" in head["row"] and "league_id" in head["row"]
    assert all(ln["row"]["match_id"] == d for ln in lines[1:])
    assert f"ARCHIVE {out.archive} rows=9" in caplog.text and "DONE deleted=1 retired=0" in caplog.text

    again = w.run(apply=True)  # nothing left to do
    assert again.code == 0 and again.plan == [] and w.archives() == [out.archive.name]


def test_a_dropped_bout_without_an_espn_id_is_deleted_too(w):
    (d,) = w.drop(("Al", "Bo"))  # a row from before ids were stored: neither fighter is on the card
    assert "cancelled_espn_id" not in w.match(d)["metadata"]
    out = w.run(apply=True)
    assert out.code == 0 and out.deleted == 1 and w.match(d) is None


# ── RETIRE, end to end ────────────────────────────────────────────────


def test_a_pinned_duplicate_is_retired_by_label_and_nothing_else_changes(w, caplog):
    k = w.fork()
    w.odds(k["fork"], 14)
    w.snapshots(k["fork"], 5)
    w.features(k["fork"])
    spare = w.prediction(k["fork"], "v0")  # an older prediction no rec references: it stays too
    rec_before = w.one("SELECT * FROM betting_recommendations WHERE id = %s", k["rec"])
    twin_before = w.one("SELECT * FROM matches WHERE id = %s", k["twin"])
    before = w.fingerprint()

    out = w.run()
    assert out.code == 0 and counts(out) == plan(retire=1) and w.fingerprint() == before
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True)
    assert out.code == 0 and (out.deleted, out.retired) == (0, 1)
    assert f"-> RETIRE pinned_duplicate twin={k['twin']}" in caplog.text
    # the duplicate holds prices, its twin none: said once, at WARNING
    assert f"ROW {k['fork']} prices_only_on_duplicate odds=14 snapshots=5" in caplog.text

    row = w.match(k["fork"])
    as_of_date = out.as_of.astimezone(timezone.utc).date().isoformat()
    assert row["status"] == "cancelled" and row["external_ids"] == {}
    assert row["metadata"] == {
        gcm.ORPHAN_OF_KEY: k["twin"],
        "orphan_note": f"mma_stale_bout_cleanup {as_of_date}: duplicate of the finished bout",
    }
    assert not fu.espn_cancelled(row["status"], row["metadata"])  # final for both fetch_upcoming upserts
    assert w.one("SELECT * FROM betting_recommendations WHERE id = %s", k["rec"]) == rec_before
    assert w.one("SELECT * FROM matches WHERE id = %s", k["twin"]) == twin_before
    assert w.children(k["fork"]) == {"predictions": 2, "odds": 14, "odds_snapshots": 5, "features_cache": 1}
    assert {r["id"] for r in w.q("SELECT id::text AS id FROM predictions WHERE match_id = %s", k["fork"])} == {
        k["prediction"],
        spare,
    }
    (line,) = read_archive(out.archive)
    assert (line["table"], line["action"], line["twin_id"]) == ("matches", "RETIRE", k["twin"])
    assert line["row"]["status"] == "scheduled" and line["row"]["metadata"] == {}  # the pre-image: how to reverse it
    assert line["prices"] == {"odds": 14, "odds_snapshots": 5, "twin_odds": 0, "twin_odds_snapshots": 0}

    # the next run keeps the row for ever, quietly
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=LOG):
        again = w.run(apply=True)
    assert again.code == 0 and counts(again) == plan(keep=1)
    assert decision(again, k["fork"]) == ("KEEP", "retired_duplicate")
    assert not tool_log(caplog)
    assert w.archives() == [out.archive.name] and w.match(k["fork"]) == row


def test_a_cancelled_pinned_duplicate_is_retired_and_keeps_its_other_metadata(w):
    k = w.fork(status="cancelled")
    w.quiet('UPDATE matches SET metadata = \'{"season_type": "regular"}\' WHERE id = %s', k["fork"])
    out = w.run(apply=True)
    assert out.code == 0 and out.retired == 1
    assert w.match(k["fork"])["metadata"].keys() == {"season_type", "orphan_of", "orphan_note"}


def test_two_forks_of_one_bout_are_both_retired_onto_the_one_twin(w):
    twin = w.finished("Lu", "Go", CARD + timedelta(hours=2), scores=(0, 1))
    forks = [w.row("Lu", "Go", CARD), w.row("Lu", "Go", CARD + timedelta(minutes=30))]
    for f in forks:
        w.rec(w.prediction(f), twin)
    out = w.run(apply=True)
    assert out.code == 0 and out.retired == 2 and counts(out) == plan(retire=2)
    assert all(w.match(f)["metadata"]["orphan_of"] == twin for f in forks)
    again = w.run(apply=True)
    assert again.code == 0 and counts(again) == plan(keep=2)


@pytest.mark.parametrize("kind", ["draw", "no_contest"])
def test_a_fork_of_a_bout_with_no_winner_is_retired(w, kind):
    k = w.fork(twin_scores=(None, None), metadata={"no_winner": kind, "result_source": "espn_scoreboard"})
    out = w.run(apply=True)
    assert out.code == 0 and out.retired == 1 and w.match(k["fork"])["metadata"]["orphan_of"] == k["twin"]


def test_a_finished_row_with_neither_scores_nor_a_no_winner_marker_is_no_twin(w):
    k = w.fork(twin_scores=(None, None), metadata={"no_winner": "abandoned"})
    out = w.run(apply=True)
    assert out.code == 3 and decision(out, k["fork"]) == ("ANOMALY", "pair_row_nearby")
    assert w.match(k["fork"])["status"] == "scheduled"


def test_an_unpinned_duplicate_is_not_labelled(w):
    k = w.fork(rec=None)
    before = w.fingerprint()
    out = w.run(apply=True)
    assert out.code == 3 and decision(out, k["fork"]) == ("ANOMALY", "unpinned_duplicate")
    assert w.fingerprint() == before and w.archives() == []


# ── KEEP ──────────────────────────────────────────────────────────────


def w_card(w) -> tuple[str, str]:
    """Two fighters that exist, for a card that lists some other bout."""
    w.fighter("Cy")
    w.fighter("Di")
    return "Cy", "Di"


def test_a_dropped_bout_a_rec_is_filed_on_is_kept_for_ever(w, caplog):
    row = w.row("Ho", "Sm", CARD)
    rec = w.rec(w.prediction(row), row, "pending")
    with w.cur() as cur:  # ESPN's finished card no longer lists it, and the grader voids its rec 72 h after kickoff
        assert fu.cancel_dropped_bouts(cur, MMA, w.league, [_card("600", _comp("7000", CARD, *w_card(w)))]) == 1
        assert gcm.void_recs_on_cancelled_matches(cur) == (1, 0)
    w.conn.commit()
    w.age(row)
    assert w.one("SELECT status, match_id::text AS match_id FROM betting_recommendations WHERE id = %s", rec) == {
        "status": "void",
        "match_id": row,
    }
    before = w.fingerprint()
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True)
    assert out.code == 0 and counts(out) == plan(keep=1) and decision(out, row) == ("KEEP", "rec_home")
    assert w.fingerprint() == before and w.archives() == []
    assert not tool_log(caplog)  # expected for ever: INFO only


def _release(w, row, espn_id):
    """ESPN re-fills the row's competition id with two other fighters: the real release, as the sweep runs it."""
    with w.cur() as cur:
        cur.execute("SELECT id, status, metadata FROM matches WHERE id = %s", (row,))
        assert fu._release_redrawn_slot(cur, MMA, espn_id, dict(cur.fetchone())) is True
    w.conn.commit()


def test_a_redrawn_release_is_reported_until_a_card_proves_it_whether_or_not_a_rec_is_filed_on_it(w, caplog):
    """The loud path for a result that missed its row. A release with a rec used to be KEEP rec_home at once
    (INFO, exit 0, for ever): the grader voids the rec 72 h after kickoff, before this tool's 96 h floor, and a
    rec on the row was read before the proof was asked for. The rows that carried money were the quiet ones."""
    bare = w.row("Br", "Bo", CARD, espn="401928114")
    held = w.row("Ba", "Ca", CARD, espn="401928115")
    rec = w.rec(w.prediction(held), held, "pending")
    _release(w, bare, "401928114")
    _release(w, held, "401928115")
    with w.cur() as cur:  # the grader, 72 h after kickoff: every open rec on a cancelled match is voided
        assert gcm.void_recs_on_cancelled_matches(cur) == (1, 0)
    w.conn.commit()
    w.age(bare, held)
    for row in (bare, held):
        m = w.match(row)
        assert m["status"] == "cancelled" and set(m["metadata"]) == {"redrawn_espn_id"}
        assert fu.redraw_release(m["status"], m["metadata"]) and not msc.drop_proof(m["metadata"])
    assert w.one("SELECT status, match_id::text AS m FROM betting_recommendations WHERE id = %s", rec) == {
        "status": "void",
        "m": held,
    }

    before = w.fingerprint()
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True)
    assert out.code == 3 and out.cause == "2 anomalies held" and w.fingerprint() == before
    assert decision(out, bare) == ("ANOMALY", "redrawn_unproven")
    assert decision(out, held) == ("ANOMALY", "redrawn_unproven")  # the same row with a rec: just as loud
    assert len(tool_log(caplog, logging.ERROR)) == 2

    # a person reviews the one with the rec and acknowledges it: that, not the rec, is what quiets it
    acks = {held: msc.Ack(held, "redrawn_unproven", "ESPN's card never listed the pairing again; reviewed")}
    out = w.run(apply=True, acks=acks)
    assert out.code == 3 and decision(out, held) == ("KEEP", "acked") and counts(out) == plan(acked=1, anomaly=1)

    # or the card finishes without either pairing: fetch_upcoming stamps both releases with ESPN's proof
    with w.cur() as cur:
        fu.cancel_dropped_bouts(cur, MMA, w.league, [_card("600", _comp("7000", CARD, *w_card(w)))])
    w.conn.commit()
    w.age(bare, held)
    for row in (bare, held):
        assert msc.drop_proof(w.match(row)["metadata"]) and "redrawn_espn_id" in w.match(row)["metadata"]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True)
    assert out.code == 0 and out.deleted == 1 and w.match(bare) is None
    assert decision(out, held) == ("KEEP", "rec_home") and w.match(held)["status"] == "cancelled"
    assert not tool_log(caplog)  # proven never fought: now it is the rec's home, at INFO, for ever
    assert w.one("SELECT status FROM betting_recommendations WHERE id = %s", rec)["status"] == "void"


def test_an_acked_anomaly_is_kept_and_a_stale_ack_is_only_a_warning(w, caplog):
    redrawn = w.row("Br", "Bo", CARD, status="cancelled", metadata={"redrawn_espn_id": "401928114"})
    gone = "00000000-0000-4000-8000-000000000001"
    acks = {
        redrawn: msc.Ack(redrawn, "redrawn_unproven", "ESPN's 11-07 card does not list the pairing; reviewed"),
        gone: msc.Ack(gone, "cancel_unproven", "a row that has since been repaired"),
    }
    assert w.run().code == 3  # without the ack it pages every day
    before = w.fingerprint()
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True, acks=acks)
    assert out.code == 0 and counts(out) == plan(acked=1) and decision(out, redrawn) == ("KEEP", "acked")
    assert w.fingerprint() == before
    assert "-> KEEP acked (redrawn_unproven)" in caplog.text
    warnings = tool_log(caplog)
    assert warnings == [
        f"STALE ACK {gone} (cancel_unproven) is no longer a stale MMA row: correct or remove its line in the ack list"
    ]

    # the row changes class: it is reported again, and its ack is called stale
    w.exec("UPDATE matches SET metadata = '{}' WHERE id = %s", redrawn)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=LOG):
        out = w.run(acks={redrawn: acks[redrawn]})
    assert out.code == 3 and decision(out, redrawn) == ("ANOMALY", "cancel_unproven")
    assert "STALE ACK" in caplog.text and "now classifies ANOMALY cancel_unproven" in caplog.text


# ── every anomaly, through the real facts ─────────────────────────────


def _open_rec_on_a_dropped_row(w):
    row = w.row("Ho", "Sm", CARD, espn="111")
    w.rec(w.prediction(row), row, "pending")
    with w.cur() as cur:
        assert fu.cancel_dropped_bouts(cur, MMA, w.league, [_card("600", _comp("7000", CARD, *w_card(w)))]) == 1
    w.conn.commit()
    w.age(row)
    return row


def _open_rec_via_a_prediction(w):
    return w.fork(rec="placed")["fork"]


def _label_without_a_twin(w):
    return w.row("Al", "Bo", CARD, status="cancelled", metadata={"orphan_of": str(uuid.uuid4()), "orphan_note": "x"})


def _label_on_a_scheduled_row(w):
    k = w.fork()
    w.quiet("UPDATE matches SET metadata = %s::jsonb WHERE id = %s", json.dumps({"orphan_of": k["twin"]}), k["fork"])
    return k["fork"]


def _label_whose_twin_is_another_pairing(w):
    other = w.finished("Ed", "Fy", CARD)
    return w.row("Al", "Bo", CARD, status="cancelled", metadata={"orphan_of": other})


def _postponed(w):
    return w.row("Al", "Bo", CARD, status="postponed")


def _live(w):
    return w.row("Al", "Bo", CARD, status="live")


def _no_status(w):
    row = w.row("Al", "Bo", CARD)
    w.quiet("UPDATE matches SET status = NULL WHERE id = %s", row)  # the column's CHECK lets NULL through
    return row


def _no_status_on_a_pinned_duplicate(w):
    k = w.fork()
    w.quiet("UPDATE matches SET status = NULL WHERE id = %s", k["fork"])
    return k["fork"]


def _no_home_fighter(w):
    row = w.row("Al", "Bo", CARD, status="cancelled")
    w.quiet("UPDATE matches SET home_team_id = NULL WHERE id = %s", row)
    return row


def _rec_filed_on_the_duplicate(w):
    k = w.fork(rec=None)
    w.rec(w.prediction(k["fork"]), k["fork"], "void")
    return k["fork"]


def _history_filed_on_the_duplicate(w):
    k = w.fork()
    w.history(k["fork"])
    return k["fork"]


def _pinning_rec_filed_on_a_third_row(w):
    k = w.fork(rec=None)
    w.rec(w.prediction(k["fork"]), w.finished("Ed", "Fy", CARD))
    return k["fork"]


def _duplicate_with_an_espn_id(w):
    k = w.fork()
    w.quiet('UPDATE matches SET external_ids = \'{"espn": "401933235"}\' WHERE id = %s', k["fork"])
    return k["fork"]


def _unpinned_duplicate(w):
    return w.fork(rec=None)["fork"]


def _twins_that_disagree(w):
    k = w.fork(hours=2, twin_scores=(1, 0))
    w.finished("Ri", "Kl", CARD + timedelta(hours=5), scores=(0, 1))
    return k["fork"]


def _twins_that_tie(w):
    k = w.fork(hours=2)
    w.finished("Ri", "Kl", CARD - timedelta(hours=2), scores=(0, 1))
    return k["fork"]


def _dropped_with_the_bout_finished_on_a_reversed_row(w):
    (d,) = w.drop(("Al", "Bo", "111"))
    w.finished("Bo", "Al", CARD + timedelta(hours=48))  # the other fighter order, two days on: never a twin
    return d


def _scheduled_with_a_reversed_finished_row(w):
    row = w.row("Al", "Bo", CARD)
    w.finished("Bo", "Al", CARD + timedelta(hours=1))  # the result sits on the reversed row: never a twin
    return row


def _scheduled_no_result(w):
    return w.row("Al", "Bo", CARD)


def _dropped_with_a_rec_via_a_prediction_filed_elsewhere(w):
    (d,) = w.drop(("Al", "Bo", "111"))
    w.rec(w.prediction(d), w.finished("Ed", "Fy", CARD), "void")
    return d


def _redrawn(w):
    return w.row("Br", "Ba", CARD, status="cancelled", metadata={"season_type": "regular", "redrawn_espn_id": "40192"})


def _redrawn_still_holding_an_espn_id(w):
    return w.row("Br", "Ba", CARD, status="cancelled", espn="40193", metadata={"redrawn_espn_id": "40192"})


def _operator_cancel(w):
    return w.row("Al", "Bo", CARD, status="cancelled")


def _espn_status_cancel(w):
    meta = {"espn_status": "STATUS_CANCELED", "status_source": "espn_scoreboard", "cancelled_espn_id": "111"}
    return w.row("Al", "Bo", CARD, status="cancelled", metadata=meta)


def _dropped_then_stamped_with_an_espn_id(w):
    (d,) = w.drop(("Al", "Bo", "111"))
    w.quiet('UPDATE matches SET external_ids = \'{"espn": "222"}\' WHERE id = %s', d)  # _stamp_identity, later
    return d


def _split_fighter(w):
    # 'Bo Two' is Bo under a second fighter row with no athlete id yet: Al v Bo WAS fought, as Al v Bo Two
    w.fighter("Bo Two", espn=None)
    (d,) = w.drop(("Al", "Bo", "111"), on_card=(("Al", "Bo Two"),))
    w.finished("Al", "Bo Two", CARD)
    return d


def _split_fighter_ours_without_an_id(w):
    w.fighter("Bo", espn=None)  # the row's own other fighter is the one without an athlete id
    (d,) = w.drop(("Al", "Bo", "111"), on_card=(("Cy", "Al"),))
    w.finished("Cy", "Al", CARD - timedelta(hours=3))
    return d


def _split_fighter_with_the_same_athlete_id(w):
    # both fighter rows carry Bo's ESPN athlete id (a split stamped on both): the same person, so the bout was fought
    bo_athlete = w.one("SELECT external_ids->>'espn' AS espn FROM teams WHERE id = %s", w.fighter("Bo"))["espn"]
    w.fighter("Bo Two", espn=bo_athlete)
    (d,) = w.drop(("Al", "Bo", "111"), on_card=(("Al", "Bo Two"),))
    w.finished("Al", "Bo Two", CARD)
    return d


def _other_bout_against_nobody(w, side):
    # Al's other bout on the card is finished, and its other side has NO fighter row (the column is nullable):
    # an unknown opponent may be Bo under a second row, so the dropped bout is held, never deleted
    (d,) = w.drop(("Al", "Bo", "111"))
    home, away = (None, w.f["Al"]) if side == "home" else (w.f["Al"], None)
    w.exec(
        "INSERT INTO matches (league_id, home_team_id, away_team_id, match_date, status, season, home_score, "
        "away_score, updated_at) VALUES (%s, %s, %s, %s, 'finished', '2026', 0, 1, %s)",
        w.league,
        home,
        away,
        CARD,
        OLD,
    )
    return d


def _other_bout_whose_home_fighter_is_missing(w):
    return _other_bout_against_nobody(w, "home")


def _other_bout_whose_away_fighter_is_missing(w):
    return _other_bout_against_nobody(w, "away")


def _dropped_with_no_updated_at(w):
    (d,) = w.drop(("Al", "Bo", "111"))
    w.quiet("UPDATE matches SET updated_at = NULL WHERE id = %s", d)
    return d


def _pinned_duplicate_with_no_updated_at(w):
    k = w.fork()
    w.quiet("UPDATE matches SET updated_at = NULL WHERE id = %s", k["fork"])
    return k["fork"]


def _void_rec(w, row):
    """A rec filed on `row` that the grader voided 72 h after the cancelled row's kickoff (no proof asked)."""
    rec = w.rec(w.prediction(row), row, "pending")
    with w.cur() as cur:
        assert gcm.void_recs_on_cancelled_matches(cur) == (1, 0)
    w.conn.commit()
    assert w.one("SELECT status, actual_result FROM betting_recommendations WHERE id = %s", rec) == {
        "status": "void",
        "actual_result": "void: match cancelled",
    }
    return row


def _redrawn_with_a_void_rec(w):
    return _void_rec(w, _redrawn(w))


def _fought_bout_left_cancelled_with_a_void_rec(w):
    # the shape prod's Bashi v Calderon was left in (a re-draw release, the NEW ESPN id on it), had it carried a rec
    return _void_rec(w, _redrawn_still_holding_an_espn_id(w))


def _operator_cancel_with_a_void_rec(w):
    return _void_rec(w, _operator_cancel(w))


def _espn_status_cancel_with_a_void_rec(w):
    return _void_rec(w, _espn_status_cancel(w))


def _operator_cancel_with_a_history_row(w):
    row = _operator_cancel(w)
    w.history(row)
    return row


def _dropped_then_stamped_with_an_espn_id_and_a_void_rec(w):
    return _void_rec(w, _dropped_then_stamped_with_an_espn_id(w))


def _split_fighter_with_a_void_rec(w):
    # the bout WAS fought, as Al v Bo Two: the rec on the dropped row must not make it a quiet keeper
    return _void_rec(w, _split_fighter(w))


ANOMALIES = [
    (_open_rec_on_a_dropped_row, "open_rec"),
    (_open_rec_via_a_prediction, "open_rec"),
    (_label_without_a_twin, "orphan_label_inconsistent"),
    (_label_on_a_scheduled_row, "orphan_label_inconsistent"),
    (_label_whose_twin_is_another_pairing, "orphan_label_inconsistent"),
    (_postponed, "stale_postponed"),
    (_live, "stale_live"),
    (_no_status, "stale_unknown_status"),
    (_no_status_on_a_pinned_duplicate, "stale_unknown_status"),
    (_no_home_fighter, "missing_fighter"),
    (_rec_filed_on_the_duplicate, "rec_filed_on_duplicate"),
    (_history_filed_on_the_duplicate, "rec_filed_on_duplicate"),
    (_pinning_rec_filed_on_a_third_row, "rec_filed_elsewhere"),
    (_duplicate_with_an_espn_id, "duplicate_with_espn_id"),
    (_unpinned_duplicate, "unpinned_duplicate"),
    (_twins_that_disagree, "ambiguous_twin"),
    (_twins_that_tie, "ambiguous_twin"),
    (_dropped_with_the_bout_finished_on_a_reversed_row, "pair_row_nearby"),
    (_scheduled_with_a_reversed_finished_row, "pair_row_nearby"),
    (_scheduled_no_result, "scheduled_no_result"),
    (_dropped_with_a_rec_via_a_prediction_filed_elsewhere, "rec_filed_elsewhere"),
    (_redrawn, "redrawn_unproven"),
    (_redrawn_still_holding_an_espn_id, "redrawn_unproven"),
    (_operator_cancel, "cancel_unproven"),
    (_espn_status_cancel, "cancel_unproven"),
    (_dropped_then_stamped_with_an_espn_id, "dropped_with_espn_id"),
    (_split_fighter, "possible_second_spelling"),
    (_split_fighter_ours_without_an_id, "possible_second_spelling"),
    (_split_fighter_with_the_same_athlete_id, "possible_second_spelling"),
    (_other_bout_whose_home_fighter_is_missing, "possible_second_spelling"),
    (_other_bout_whose_away_fighter_is_missing, "possible_second_spelling"),
    (_dropped_with_no_updated_at, "no_updated_at"),
    (_pinned_duplicate_with_no_updated_at, "no_updated_at"),
    # a rec filed on a cancelled row is never a reason to keep it quietly: the same anomaly as without the rec
    (_redrawn_with_a_void_rec, "redrawn_unproven"),
    (_fought_bout_left_cancelled_with_a_void_rec, "redrawn_unproven"),
    (_operator_cancel_with_a_void_rec, "cancel_unproven"),
    (_espn_status_cancel_with_a_void_rec, "cancel_unproven"),
    (_operator_cancel_with_a_history_row, "cancel_unproven"),
    (_dropped_then_stamped_with_an_espn_id_and_a_void_rec, "dropped_with_espn_id"),
    (_split_fighter_with_a_void_rec, "possible_second_spelling"),
]


@pytest.mark.parametrize("build, reason", ANOMALIES, ids=[b.__name__.lstrip("_") for b, _ in ANOMALIES])
def test_an_anomaly_is_reported_with_its_remedy_and_nothing_is_written(w, caplog, build, reason):
    row = build(w)
    before = w.fingerprint()
    with caplog.at_level(logging.ERROR, logger=LOG):
        out = w.run(apply=True)
    assert decision(out, row) == ("ANOMALY", reason), [msc.row_line(p) for p in out.plan]
    assert out.code == 3 and out.cause == "1 anomaly held"
    assert w.fingerprint() == before and w.archives() == []
    (line,) = [r.getMessage() for r in caplog.records if f"ROW {row} " in r.getMessage()]
    (p,) = [p for p in out.plan if p.facts.id == row]
    sentence = msc.remedy(p)
    assert line.endswith(f"— {sentence}") and f"-> ANOMALY {reason}" in line
    assert "<dates>" not in sentence and "<twin>" not in sentence  # the row's own days and twin, not a placeholder
    if reason not in ("open_rec", "unpinned_duplicate"):  # those two word the sentence by the row's facts
        assert sentence == msc.REMEDIES[reason].replace("<dates>", msc.card_days(p.facts.match_date))


def test_the_anomaly_scenarios_reach_every_reason():
    # 'stale_unknown_status' is a row with NO status: the column's CHECK names five values and lets NULL through
    assert {reason for _b, reason in ANOMALIES} == set(msc.REMEDIES)


# ── a remedy names a tool that plans THIS row ─────────────────────────
#
# The sentence is only worth printing if the tool it names does something for the row. These run the two
# operator tools' own planning (read-only) over the same database and compare.


def _remedy(out, match_id) -> str:
    (p,) = [p for p in out.plan if p.facts.id == match_id]
    return msc.remedy(p)


def _rec_repair_plan(w, tmp_path) -> dict:
    """repair_stranded_recs.py --sport mma, dry run: its PLAN counts."""
    res = rsr.run(w.conn, ["mma"], stale_after_hours=96, out_csv=str(tmp_path / f"rsr_{uuid.uuid4().hex}.csv"))
    w.conn.rollback()
    return res["plan"]


def _orphan_tool_plan(w) -> dict[str, tuple[str, str]]:
    """repair_fixture_orphans.py --sport mma, dry run: {match id: (action, twin id)}."""
    with w.cur() as cur:
        cur.execute(rfo.LIST_CANDIDATES_SQL, ("mma", rfo.CANDIDATE_STATUSES["mma"], datetime.now(timezone.utc), "96"))
        candidates = [dict(r) for r in cur.fetchall()]
        planned = rfo.plan(
            candidates,
            lambda c: rsr.find_twins(cur, c["id"], c["home_team_id"], c["away_team_id"], c["match_date"], 72),
            rfo.policy_for("mma", False),
        )
    w.conn.rollback()
    return {e["match_id"]: (e["action"], e.get("twin_id") or "") for e in planned["entries"]}


def test_an_open_rec_on_a_duplicate_of_a_scored_bout_is_sent_to_the_rec_repair_which_plans_it(w, tmp_path):
    k = w.fork(rec=None)
    w.rec(w.prediction(k["fork"]), k["fork"], "pending")
    out = w.run()
    assert decision(out, k["fork"]) == ("ANOMALY", "open_rec")
    assert _remedy(out, k["fork"]) == (
        f"an open rec sits on a stale duplicate of a finished bout: settle it from the twin {k['twin']} with "
        "repair_stranded_recs.py --sport mma (dry run, then --apply); never acked"
    )
    planned = _rec_repair_plan(w, tmp_path)
    assert (planned["candidates"], planned["settle"], planned["no_twin"]) == (1, 1, 0)


def test_an_open_rec_on_a_bout_with_no_result_is_sent_to_the_backfill_not_to_a_tool_that_plans_nothing(
    w, tmp_path, monkeypatch
):
    """A stale 'scheduled' row with a pending rec and no finished twin (its card's results were missed, or the
    card proved nothing about it). The old sentence named repair_stranded_recs.py, which plans nothing here and
    refuses --void-no-twin for MMA, and open_rec can never be acked: a daily exit 3 with no way out."""
    row = w.row("Al", "Bo", CARD)
    w.rec(w.prediction(row), row, "pending")
    out = w.run()
    assert decision(out, row) == ("ANOMALY", "open_rec")
    sentence = _remedy(out, row)
    assert sentence == msc.OPEN_REC_BACKFILL.replace("<dates>", msc.card_days(CARD))
    assert f"backfill_results.py --sport mma --dates {msc.card_days(CARD)} (dry run" in sentence
    assert "repair_stranded_recs" not in sentence and sentence.endswith("never acked")
    planned = _rec_repair_plan(w, tmp_path)
    assert (planned["candidates"], planned["settle"], planned["void_no_twin"], planned["no_twin"]) == (1, 0, 0, 1)
    with pytest.raises(rsr.UnsafeRequest, match="--void-no-twin is refused for mma"):
        rsr.run(w.conn, ["mma"], stale_after_hours=96, void_no_twin=True, out_csv=str(tmp_path / "void.csv"))
    w.conn.rollback()

    # what the backfill does for it (backfill_results.settle's two steps): ESPN's card lists the bout as fought,
    # the result takes, and the grader settles the rec on it
    monkeypatch.setattr(fu, "espn_core_result", lambda *a: pytest.fail("no network call in a test"))
    with w.cur() as cur:
        assert fu.record_results(cur, MMA, w.league, [_card("600", _comp("7000", CARD, "Al", "Bo"))], "ufc") == 1
        for match in gcm.list_finished_matches(cur, 0, row):
            assert gcm.grade_match(cur, match)["recs_settled"] == 1
    w.conn.commit()
    assert w.match(row)["status"] == "finished"
    assert w.one("SELECT status FROM betting_recommendations WHERE match_id = %s", row)["status"] == "won"
    assert w.run().plan == []


def test_an_open_rec_no_tool_plans_is_not_sent_to_one(w, tmp_path):
    # a duplicate of a bout fought to NO winner (repair_stranded_recs wants both scores), and a 'placed' rec on a
    # duplicate of a scored one (it reads only 'pending'): the sentence says so and names what unblocks it
    k = w.fork(rec=None, twin_scores=(None, None), metadata={"no_winner": "draw", "result_source": "espn_scoreboard"})
    w.rec(w.prediction(k["fork"]), k["fork"], "pending")
    placed = w.fork(home="Lu", away="Go", rec=None)
    w.rec(w.prediction(placed["fork"]), placed["fork"], "placed")
    out = w.run()
    for row in (k["fork"], placed["fork"]):
        assert decision(out, row) == ("ANOMALY", "open_rec") and _remedy(out, row) == msc.OPEN_REC_MANUAL
    planned = _rec_repair_plan(w, tmp_path)  # it sees the pending one, finds no twin; the placed one not at all
    assert (planned["candidates"], planned["settle"], planned["no_twin"]) == (1, 0, 1)
    # the first thing the sentence names: the placed rec set back to pending is then the rec repair's
    w.exec("UPDATE betting_recommendations SET status = 'pending' WHERE match_id = %s", placed["fork"])
    out = w.run()
    assert _remedy(out, placed["fork"]).startswith("an open rec sits on a stale duplicate of a finished bout: settle")
    assert _rec_repair_plan(w, tmp_path)["settle"] == 1


def test_the_unpinned_duplicate_remedy_names_the_action_the_orphan_tool_plans(w):
    """The sentence tells the operator to pin the row with --expect-rows: the action it names must be the one the
    tool plans, or the pinned apply refuses. For a duplicate of a bout with no winner the tool sees no twin."""
    scored = w.fork(rec=None)
    draw = w.fork(home="Ga", away="Ka", rec=None, twin_scores=(None, None), metadata={"no_winner": "draw"})
    out = w.run()
    for k in (scored, draw):
        assert decision(out, k["fork"]) == ("ANOMALY", "unpinned_duplicate")
    tool = _orphan_tool_plan(w)
    assert tool[scored["fork"]] == ("merge_delete", scored["twin"])
    assert "listing exactly this row as merge_delete" in _remedy(out, scored["fork"])
    assert f"grade_completed_matches.py --match-id {scored['twin']};" in _remedy(out, scored["fork"])
    assert tool[draw["fork"]] == ("delete_no_twin", "")
    sentence = _remedy(out, draw["fork"])
    assert sentence == msc.UNPINNED_NO_WINNER.replace("<twin>", draw["twin"])
    assert "listing exactly this row as delete_no_twin" in sentence and "merge_delete" not in sentence


def test_a_replacement_opponent_with_a_different_athlete_id_does_not_hold_the_delete(w):
    (d,) = w.drop(("Al", "Bo", "111"), on_card=(("Al", "Cy"),))  # Al fought Cy instead: two identified people
    w.finished("Al", "Cy", CARD)
    out = w.run(apply=True)
    assert out.code == 0 and out.deleted == 1 and w.match(d) is None


def test_a_fighters_other_bout_a_week_on_is_not_a_second_spelling_question(w):
    w.fighter("Be", espn=None)  # Azamat Bekoev's shape: no athlete id, and his opponent fights again next card
    (d,) = w.drop(("Pe", "Be", "111"))
    w.finished("Pe", "Ko", CARD + timedelta(hours=169))
    out = w.run(apply=True)
    assert out.code == 0 and out.deleted == 1 and w.match(d) is None


def test_a_fighters_other_cancelled_bout_says_nothing_about_a_second_spelling(w):
    w.fighter("Zed", espn=None)  # no athlete id: had Al FOUGHT Zed, Al v Bo would be held
    rows = w.drop(("Al", "Bo", "111"), ("Al", "Zed", "112"))  # but the card dropped both bouts: neither was fought
    out = w.run(apply=True)
    assert out.code == 0 and out.deleted == 2 and all(w.match(row) is None for row in rows)


def test_a_dropped_row_whose_pairing_is_listed_again_nearby_is_held_and_so_is_the_new_row(w):
    (d,) = w.drop(("Al", "Bo", "111"))
    again = w.row("Bo", "Al", CARD + timedelta(hours=48), espn="222")  # re-listed in the other order, never resulted
    before = w.fingerprint()
    out = w.run(apply=True)
    assert out.code == 3 and out.cause == "2 anomalies held" and w.fingerprint() == before
    assert decision(out, d) == ("ANOMALY", "pair_row_nearby")
    assert decision(out, again) == ("ANOMALY", "scheduled_no_result")  # a cancelled row is nobody's pair row


def test_a_dropped_row_with_a_finished_pair_row_without_scores_is_never_deleted(w):
    (d,) = w.drop(("Al", "Bo", "111"))
    w.finished("Al", "Bo", CARD + timedelta(hours=30), scores=(None, None))  # no scores, no marker: not a twin
    before = w.fingerprint()
    out = w.run(apply=True)
    assert out.code == 3 and decision(out, d) == ("ANOMALY", "pair_row_nearby") and w.fingerprint() == before
    # the same row three days and an hour on is another booking, not this one
    w.quiet("UPDATE matches SET match_date = %s WHERE status = 'finished'", CARD + timedelta(hours=73))
    out = w.run()
    assert decision(out, d) == ("DELETE", "dropped_from_card")


def test_a_dropped_row_whose_bout_was_fought_as_a_draw_on_another_row_is_never_deleted(w):
    (d,) = w.drop(("Al", "Bo", "111"))
    w.finished("Al", "Bo", CARD + timedelta(hours=2), scores=(None, None), metadata={"no_winner": "draw"})
    out = w.run(apply=True)  # a twin: the row is a duplicate nobody pins, the merge tool's
    assert out.code == 3 and decision(out, d) == ("ANOMALY", "unpinned_duplicate") and w.match(d) is not None


# ── the three windows, both sides of each ─────────────────────────────


@pytest.mark.parametrize("hours, retired", [(72, True), (73, False), (-72, True), (-73, False)])
def test_a_finished_row_outside_the_twin_window_is_no_twin(w, hours, retired):
    """The window is the only thing that says WHICH finished row a duplicate is retired onto: without it an
    earlier fight of a rematch, months away, would be the 'twin' a stale row is labelled a duplicate of."""
    k = w.fork(hours=hours)
    out = w.run(apply=True)
    if retired:  # the bound is inclusive, on both sides
        assert out.code == 0 and out.retired == 1 and decision(out, k["fork"]) == ("RETIRE", "pinned_duplicate")
        assert w.match(k["fork"])["metadata"]["orphan_of"] == k["twin"]
    else:  # 73 h away, either side: not this bout's result, and (PAIR_WINDOW_HOURS 72) not a pair row either
        assert out.code == 3 and out.retired == 0 and decision(out, k["fork"]) == ("ANOMALY", "scheduled_no_result")
        row = w.match(k["fork"])
        assert row["status"] == "scheduled" and row["metadata"] == {}


def test_the_twin_window_is_the_runs_own(w):
    k = w.fork(hours=30)
    out = w.run(apply=True, twin_window_hours=24)  # asked with a narrower window: the finished row is no twin
    assert out.retired == 0 and decision(out, k["fork"]) == ("ANOMALY", "pair_row_nearby")
    assert w.match(k["fork"])["status"] == "scheduled"
    out = w.run(apply=True, twin_window_hours=30)
    assert out.code == 0 and out.retired == 1


def test_a_wider_twin_window_reaches_the_retire_statement_too(w):
    """The RETIRE statement re-asserts the window of THIS run, not the default: a twin 80 h away is one under
    --twin-window-hours 100, in the plan and in the guarded write alike."""
    k = w.fork(hours=80)
    out = w.run(apply=True)  # the default 72 h: no twin, and no pair row either
    assert out.retired == 0 and decision(out, k["fork"]) == ("ANOMALY", "scheduled_no_result")
    out = w.run(apply=True, twin_window_hours=100)
    assert out.code == 0 and out.retired == 1 and decision(out, k["fork"]) == ("RETIRE", "pinned_duplicate")
    assert w.match(k["fork"])["metadata"]["orphan_of"] == k["twin"]


@pytest.mark.parametrize("hours, held", [(72, True), (73, False), (-72, True), (-73, False)])
def test_the_pair_window_has_two_bounds(w, hours, held):
    (d,) = w.drop(("Al", "Bo", "111"))
    w.finished("Al", "Bo", CARD + timedelta(hours=hours), scores=(None, None))  # no result: a pair row, not a twin
    out = w.run()
    assert decision(out, d) == (("ANOMALY", "pair_row_nearby") if held else ("DELETE", "dropped_from_card"))


@pytest.mark.parametrize("hours, held", [(24, True), (25, False), (-24, True), (-25, False)])
def test_the_other_bout_window_has_two_bounds(w, hours, held):
    w.fighter("Zed", espn=None)  # no athlete id: a bout against him nearby is a second-spelling question
    (d,) = w.drop(("Al", "Bo", "111"))
    w.finished("Al", "Zed", CARD + timedelta(hours=hours))
    out = w.run()
    assert decision(out, d) == (("ANOMALY", "possible_second_spelling") if held else ("DELETE", "dropped_from_card"))


# ── selection ─────────────────────────────────────────────────────────


def test_only_stale_unfinished_mma_rows_are_ever_read(w):
    (revived,) = w.drop(("Al", "Bo"))
    with w.cur() as cur:  # ESPN lists the bout after all: the result takes, and the drop metadata stays on the row
        assert fu.insert_finished_match(cur, MMA, w.league, w.f["Al"], w.f["Bo"], CARD, None, 1, 0, {}) == 1
    w.conn.commit()
    w.age(revived)
    row = w.match(revived)
    assert row["status"] == "finished" and row["metadata"]["espn_status"] == fu.DROPPED_FROM_CARD

    proof = w.one("SELECT metadata FROM matches WHERE id = %s", revived)["metadata"]
    others = {}
    for sport in ("tennis", "soccer"):  # the very shape the tool deletes, in another sport (no code writes this)
        league = w.insert("INSERT INTO leagues (name, country, sport) VALUES (%s, 'X', %s)", f"{sport} league", sport)
        others[sport] = w.row(f"{sport} A", f"{sport} B", CARD, status="cancelled", metadata=proof, league=league)
        w.exec("UPDATE teams SET sport = %s WHERE name LIKE %s", sport, f"{sport} %")
    young = w.row(
        "Ed", "Fy", NOW - timedelta(hours=95), status="cancelled", metadata=proof
    )  # the sweep can still fix it
    future = w.row("Gi", "Ha", NOW + timedelta(days=7), status="cancelled", metadata={"redrawn_espn_id": "1"})
    before = w.fingerprint()

    # as_of=NOW: the rows are dated from this module's import-time clock, and the 95 h row is one hour from the
    # floor. Measured from the database's now() it would turn stale (and fail this test) on a machine that was
    # suspended, or stalled for an hour, between the import and this test.
    out = w.run(apply=True, as_of=NOW)
    assert out.code == 0 and out.plan == [] and w.fingerprint() == before
    for row_id in (revived, young, future, *others.values()):
        assert w.match(row_id) is not None
    # one hour later the young row is stale, and only it
    w.quiet("UPDATE matches SET match_date = match_date - interval '2 hours' WHERE id = %s", young)
    out = w.run(as_of=NOW)
    assert [p.facts.id for p in out.plan] == [young] and decision(out, young) == ("DELETE", "dropped_from_card")


def test_a_row_with_no_league_is_out_of_scope_and_one_with_no_status_is_reported(w):
    # Nothing in the pipeline writes either shape; the columns allow both. Without a league a row has no sport,
    # so this tool (MMA rows only) never reads it: the documented limit. Without a status it is MMA and stale:
    # `status <> 'finished'` is NULL for it, and the row used to be skipped without a word.
    stray = w.row("Cy", "Di", CARD)
    w.quiet("UPDATE matches SET league_id = NULL WHERE id = %s", stray)
    blank = w.row("Al", "Bo", CARD)
    w.quiet("UPDATE matches SET status = NULL WHERE id = %s", blank)
    out = w.run(apply=True)
    assert [p.facts.id for p in out.plan] == [blank] and out.code == 3
    assert decision(out, blank) == ("ANOMALY", "stale_unknown_status")
    (p,) = out.plan
    assert f"ROW {blank} Al v Bo {CARD:%Y-%m-%dT%H:%MZ} no-status -> ANOMALY stale_unknown_status" == msc.row_line(p)
    assert w.match(stray) is not None and w.match(blank)["status"] is None  # neither is ever written


def test_a_row_with_no_status_still_holds_the_bouts_around_it(w):
    # `o.status <> 'cancelled'` is NULL for a row with no status: it used to vanish from the pair rows and from
    # a fighter's other bouts, the two facts that keep a dropped bout from being deleted.
    w.fighter("Zed", espn=None)  # no athlete id: a bout against him nearby is a second-spelling question
    (paired,) = w.drop(("Al", "Bo", "111"))
    (spelled,) = w.drop(("Ed", "Fy", "112"), event="601")
    pair = w.row("Bo", "Al", CARD + timedelta(hours=2))  # the pairing again, the other order, never resulted
    other = w.row("Ed", "Zed", CARD + timedelta(hours=1))  # Ed's other bout that night
    assert decision(w.run(), paired) == ("ANOMALY", "pair_row_nearby")
    assert decision(w.run(), spelled) == ("ANOMALY", "possible_second_spelling")
    w.quiet("UPDATE matches SET status = NULL WHERE id = ANY(%s::uuid[])", [pair, other])
    out = w.run(apply=True)
    assert out.code == 3 and out.cause == "4 anomalies held" and out.deleted == 0
    assert decision(out, paired) == ("ANOMALY", "pair_row_nearby")
    assert decision(out, spelled) == ("ANOMALY", "possible_second_spelling")
    assert {decision(out, row) for row in (pair, other)} == {("ANOMALY", "stale_unknown_status")}
    assert w.match(paired) is not None and w.match(spelled) is not None


def test_as_of_moves_the_floor_back(w):
    (d,) = w.drop(("Al", "Bo"))
    assert counts(w.run()) == plan(delete=1)
    assert w.run(as_of=CARD + timedelta(hours=95)).plan == []
    assert counts(w.run(as_of=CARD + timedelta(hours=97))) == plan(delete=1)
    assert w.run(stale_after_hours=24 * 11).plan == []


# ── the dry run ───────────────────────────────────────────────────────


def test_the_dry_run_writes_nothing_and_reads_in_a_read_only_transaction(w, monkeypatch):
    w.drop(("Al", "Bo"))
    w.fork()
    w.row("Ed", "Fy", CARD)
    seen = []
    real = msc.load_facts

    def spy(cur, *args):
        shown = []
        for setting in ("transaction_read_only", "transaction_isolation", "lock_timeout", "statement_timeout"):
            cur.execute(f"SHOW {setting}")
            shown.append(cur.fetchone()[setting])
        seen.append(tuple(shown))
        return real(cur, *args)

    monkeypatch.setattr(msc, "load_facts", spy)
    before = w.fingerprint()
    out = w.run()
    assert out.code == 3 and counts(out) == plan(delete=1, retire=1, anomaly=1)
    # the plan's read carries the same two timeouts as the write: a lock a migration holds ends it, bounded
    read = ("on", "repeatable read", "10s", "1min")
    assert seen == [read] and w.fingerprint() == before and w.archives() == []
    out = w.run(apply=True)
    assert out.code == 3 and (out.deleted, out.retired) == (1, 1)
    assert seen == [read] * 2 + [("off", "repeatable read", "10s", "1min")]
    assert (msc.LOCK_TIMEOUT, msc.STATEMENT_TIMEOUT) == ("10s", "60s")
    with w.cur() as cur:  # SET LOCAL: nothing of either timeout outlives the tool's transactions
        cur.execute("SHOW lock_timeout")
        assert cur.fetchone()["lock_timeout"] == "0"
        cur.execute("SHOW statement_timeout")
        assert cur.fetchone()["statement_timeout"] == "0"
    w.conn.rollback()


def test_a_plan_read_behind_a_table_lock_is_exit_1_within_the_lock_timeout_not_an_unbounded_wait(
    w, dsn, monkeypatch, caplog
):
    """A migration, a VACUUM FULL or a wrapper's DDL holds matches. The read used to wait for it without a bound:
    under the DAG until `timeout 300` killed it (124, no line, no page), by hand for ever — and an --apply that an
    operator believed cancelled would plan and write once the lock cleared."""
    (d,) = w.drop(("Al", "Bo", "111"))
    monkeypatch.setattr(msc, "LOCK_TIMEOUT", "300ms")
    other = psycopg2.connect(**dsn)
    try:
        with other.cursor() as oc:
            oc.execute("LOCK TABLE matches IN ACCESS EXCLUSIVE MODE")
        for apply in (False, True):
            caplog.clear()
            started = time.monotonic()
            with caplog.at_level(logging.ERROR, logger=LOG):
                out = w.run(apply=apply)
            assert time.monotonic() - started < 10
            assert out.code == 1 and out.plan == [] and (out.deleted, out.retired) == (0, 0)
            assert out.cause.startswith("reading the plan failed: canceling statement due to lock timeout")
            assert "the database is busy" in out.cause and "the next run retries" in out.cause
            assert "ERROR: reading the plan failed" in caplog.text and "nothing written" in caplog.text
    finally:
        other.rollback()
        other.close()
    assert w.match(d) is not None and w.archives() == []
    assert w.run(apply=True).deleted == 1  # the lock is gone: the next run goes through


def test_a_statement_that_runs_past_the_statement_timeout_ends_the_plan_read(w, monkeypatch):
    w.drop(("Al", "Bo", "111"))
    monkeypatch.setattr(msc, "STATEMENT_TIMEOUT", "200ms")
    monkeypatch.setattr(msc, "RECS_BY_MATCH_SQL", "SELECT %(ids)s::text AS row_id, 'void' AS status FROM pg_sleep(5)")
    started = time.monotonic()
    out = w.run()
    assert time.monotonic() - started < 4
    assert out.code == 1 and out.cause.startswith("reading the plan failed: canceling statement due to statement")
    assert "the database is busy" in out.cause and "the next run retries" in out.cause
    assert w.one("SELECT 1 AS ok")["ok"] == 1  # rolled back: the connection is not left in a failed transaction


def test_a_plan_that_cannot_be_read_is_exit_1_in_both_modes_and_leaves_the_connection_usable(w, caplog):
    """A facts statement the database rejects (here: a table renamed away, as after a schema change) must be a
    red task, never a green one with an empty plan."""
    (d,) = w.drop(("Al", "Bo"))
    w.exec("ALTER TABLE odds_snapshots RENAME TO odds_snapshots_gone")
    for apply in (False, True):
        caplog.clear()
        with caplog.at_level(logging.ERROR, logger=LOG):
            out = w.run(apply=apply)
        assert out.code == 1 and out.cause.startswith("reading the plan failed: ") and out.plan == []
        assert 'relation "odds_snapshots" does not exist' in out.cause
        assert "ERROR: reading the plan failed" in caplog.text
    assert w.one("SELECT 1 AS ok")["ok"] == 1 and w.match(d) is not None and w.archives() == []


def test_the_safe_writes_commit_and_the_run_still_exits_3_for_an_anomaly(w, caplog):
    (d,) = w.drop(("Al", "Bo"))
    k = w.fork()
    lost = w.row("Ed", "Fy", CARD)
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True)
    assert out.code == 3 and out.cause == "1 anomaly held" and (out.deleted, out.retired) == (1, 1)
    assert w.match(d) is None and w.match(k["fork"])["status"] == "cancelled" and w.match(lost)["status"] == "scheduled"
    assert "PLAN delete=1 retire=1 keep=0 acked=0 wait=0 anomaly=1" in caplog.text
    again = w.run(apply=True)  # every day until it is resolved or acked
    assert again.code == 3 and counts(again) == plan(keep=1, anomaly=1) and (again.deleted, again.retired) == (0, 0)


# ── each guard of the two write statements, on its own ────────────────
#
# For every named guard: after a change that breaks ONLY that guard, the statement refuses the row; and the same
# statement built WITHOUT that guard would write it (or, for a rec, die on the foreign key and take the whole
# batch with it). So no guard is dead, and removing any one fails a test.


def _planned(w, match_id) -> "msc.Planned":
    with w.cur() as cur:
        cur.execute("SELECT now() AS now")
        as_of = cur.fetchone()["now"]
        (p,) = [p for p in msc.plan_rows(msc.load_facts(cur, as_of, 96, 72), {}) if p.facts.id == match_id]
    w.conn.rollback()
    return p


def _delete_world(w):
    w.fighter("Xa")
    (d,) = w.drop(("Al", "Bo", "111"))
    return {"row": d, "other": w.finished("Ed", "Fy", CARD)}


def _d_sport(w, k):
    w.exec("UPDATE leagues SET sport = 'tennis' WHERE id = %s", w.league)


def _d_status(w, k):
    w.quiet("UPDATE matches SET status = 'scheduled' WHERE id = %s", k["row"])


def _d_proof_source(w, k):
    w.quiet('UPDATE matches SET metadata = metadata || \'{"status_source": "operator"}\' WHERE id = %s', k["row"])


def _d_proof_status(w, k):
    w.quiet('UPDATE matches SET metadata = metadata || \'{"espn_status": "STATUS_CANCELED"}\' WHERE id = %s', k["row"])


def _d_orphan(w, k):
    w.quiet(
        "UPDATE matches SET metadata = metadata || %s::jsonb WHERE id = %s",
        json.dumps({"orphan_of": k["other"]}),
        k["row"],
    )


def _d_espn(w, k):
    w.quiet('UPDATE matches SET external_ids = \'{"espn": "999"}\' WHERE id = %s', k["row"])


def _d_match_date(w, k):
    w.quiet("UPDATE matches SET match_date = match_date + interval '1 minute' WHERE id = %s", k["row"])


def _d_home(w, k):
    w.quiet("UPDATE matches SET home_team_id = %s WHERE id = %s", w.f["Xa"], k["row"])


def _d_away(w, k):
    w.quiet("UPDATE matches SET away_team_id = %s WHERE id = %s", w.f["Xa"], k["row"])


def _d_updated_at(w, k):
    w.exec("UPDATE matches SET venue = venue WHERE id = %s", k["row"])  # any update at all: the trigger stamps it


def _d_floor(w, k):
    return {"as_of": CARD + timedelta(hours=95)}  # the same row, asked about before it was stale


def _d_rec_by_match(w, k):
    w.rec(None, k["row"], "void")


def _d_history(w, k):
    w.history(k["row"])


def _d_rec_via_prediction(w, k):
    w.rec(w.prediction(k["row"]), k["other"], "void")


WRITES = "writes"
FK_ERROR = "dies on the foreign key"
DELETE_GUARD_CASES = {
    "sport": (_d_sport, WRITES),
    "status": (_d_status, WRITES),
    "proof_source": (_d_proof_source, WRITES),
    "proof_status": (_d_proof_status, WRITES),
    "no_orphan_label": (_d_orphan, WRITES),
    "no_espn_id": (_d_espn, WRITES),
    "match_date": (_d_match_date, WRITES),
    "home": (_d_home, WRITES),
    "away": (_d_away, WRITES),
    "updated_at": (_d_updated_at, WRITES),
    "floor": (_d_floor, WRITES),
    "no_rec_by_match": (_d_rec_by_match, FK_ERROR),
    "no_history_by_match": (_d_history, WRITES),  # and silently unlinks the history row (SET NULL)
    "no_rec_via_prediction": (_d_rec_via_prediction, FK_ERROR),
}


def test_every_delete_guard_has_a_case():
    assert set(DELETE_GUARD_CASES) == {name for name, _sql in msc.DELETE_GUARDS}


@pytest.mark.parametrize("guard", sorted(DELETE_GUARD_CASES))
def test_the_delete_refuses_a_row_that_fails_one_guard_and_only_that_guard_stops_it(w, guard):
    k = _delete_world(w)
    p = _planned(w, k["row"])
    assert p.decision.action == "DELETE"
    params = msc.delete_params([p], p.facts.match_date + timedelta(days=10), 96)
    with w.cur() as cur:  # the row as planned passes every guard
        cur.execute(msc.DELETE_SQL, params)
        assert [r["id"] for r in cur.fetchall()] == [k["row"]]
    w.conn.rollback()

    change, unguarded = DELETE_GUARD_CASES[guard]
    params.update(change(w, k) or {})
    before = w.fingerprint()
    with w.cur() as cur:
        cur.execute(msc.DELETE_SQL, params)
        assert cur.fetchall() == []
    w.conn.commit()
    assert w.fingerprint() == before and w.match(k["row"]) is not None

    without = msc.delete_sql([g for g in msc.DELETE_GUARDS if g[0] != guard])
    with w.cur() as cur:
        if unguarded == FK_ERROR:
            with pytest.raises(pg_errors.ForeignKeyViolation):
                cur.execute(without, params)
        else:
            cur.execute(without, params)
            assert [r["id"] for r in cur.fetchall()] == [k["row"]]
    w.conn.rollback()


def _retire_world(w):
    w.fighter("Xa")
    k = w.fork()
    k["other"] = w.finished("Ed", "Fy", CARD)
    return k


def _r_sport(w, k):
    w.exec("UPDATE leagues SET sport = 'tennis' WHERE id = %s", w.league)


def _r_status(w, k):
    w.quiet("UPDATE matches SET status = 'cancelled' WHERE id = %s", k["fork"])  # allowed, but not what was seen


def _r_status_allowed(w, k):
    w.quiet("UPDATE matches SET status = 'postponed' WHERE id = %s", k["fork"])
    return {"status": "postponed"}  # even a plan that saw it


def _r_match_date(w, k):
    w.quiet("UPDATE matches SET match_date = match_date + interval '1 minute' WHERE id = %s", k["fork"])


def _r_home(w, k):  # the twin moves with it, so only the observed value differs
    w.quiet("UPDATE matches SET home_team_id = %s WHERE id = ANY(%s::uuid[])", w.f["Xa"], [k["fork"], k["twin"]])


def _r_away(w, k):
    w.quiet("UPDATE matches SET away_team_id = %s WHERE id = ANY(%s::uuid[])", w.f["Xa"], [k["fork"], k["twin"]])


def _r_updated_at(w, k):
    w.exec("UPDATE matches SET venue = venue WHERE id = %s", k["fork"])


def _r_floor(w, k):
    return {"as_of": CARD + timedelta(hours=95)}


def _r_orphan(w, k):
    w.quiet("UPDATE matches SET metadata = %s::jsonb WHERE id = %s", json.dumps({"orphan_of": k["other"]}), k["fork"])


def _r_espn(w, k):
    w.quiet('UPDATE matches SET external_ids = \'{"espn": "999"}\' WHERE id = %s', k["fork"])


def _r_rec_by_match(w, k):
    w.rec(None, k["fork"], "void")


def _r_history(w, k):
    w.history(k["fork"])


def _r_pinned(w, k):
    w.exec("DELETE FROM betting_recommendations WHERE id = %s", k["rec"])


def _r_open_rec(w, k):
    w.exec("UPDATE betting_recommendations SET status = 'pending' WHERE id = %s", k["rec"])


def _r_recs_on_twin(w, k):
    w.exec("UPDATE betting_recommendations SET match_id = %s WHERE id = %s", k["other"], k["rec"])


def _r_twin_finished(w, k):
    w.quiet("UPDATE matches SET status = 'scheduled' WHERE id = %s", k["twin"])


def _r_twin_kickoff(w, k):
    w.quiet("UPDATE matches SET match_date = match_date + interval '1 minute' WHERE id = %s", k["twin"])


def _r_twin_pair(w, k):
    w.quiet("UPDATE matches SET home_team_id = %s WHERE id = %s", w.f["Xa"], k["twin"])


# The second half of a guard that has two: a case per half, or the half its one case does not break can be
# weakened (not removed) without a test noticing.
def _r_status_allowed_live(w, k):
    w.quiet("UPDATE matches SET status = 'live' WHERE id = %s", k["fork"])
    return {"status": "live"}  # even a plan that saw it live


def _r_open_rec_placed(w, k):
    w.exec("UPDATE betting_recommendations SET status = 'placed' WHERE id = %s", k["rec"])


def _r_recs_on_twin_filed_nowhere(w, k):  # match_id NULL: `<>` would let it through, IS DISTINCT FROM does not
    w.exec("UPDATE betting_recommendations SET match_id = NULL WHERE id = %s", k["rec"])


def _r_twin_pair_away(w, k):
    w.quiet("UPDATE matches SET away_team_id = %s WHERE id = %s", w.f["Xa"], k["twin"])


def _r_twin_window(w, k, hours):
    """The twin sits `hours` from the row, outside the 72 h twin window, and the plan's values say so too (a plan
    that somehow saw it there): every other guard passes, only the window's own predicate refuses."""
    kickoff = CARD + timedelta(hours=hours)
    w.quiet("UPDATE matches SET match_date = %s WHERE id = %s", kickoff, k["twin"])
    return {"twin_match_date": kickoff}


def _r_twin_window_after(w, k):
    return _r_twin_window(w, k, 73)


def _r_twin_window_before(w, k):
    return _r_twin_window(w, k, -73)


RETIRE_GUARD_CASES = {
    "sport": [_r_sport],
    "status": [_r_status],
    "status_allowed": [_r_status_allowed, _r_status_allowed_live],
    "match_date": [_r_match_date],
    "home": [_r_home],
    "away": [_r_away],
    "updated_at": [_r_updated_at],
    "floor": [_r_floor],
    "no_orphan_label": [_r_orphan],
    "no_espn_id": [_r_espn],
    "no_rec_by_match": [_r_rec_by_match],
    "no_history_by_match": [_r_history],
    "pinned": [_r_pinned],
    "no_open_rec": [_r_open_rec, _r_open_rec_placed],
    "recs_on_twin": [_r_recs_on_twin, _r_recs_on_twin_filed_nowhere],
    "twin_finished": [_r_twin_finished],
    "twin_kickoff": [_r_twin_kickoff],
    "twin_pair": [_r_twin_pair, _r_twin_pair_away],
    "twin_window": [_r_twin_window_after, _r_twin_window_before],
}
RETIRE_CASES = [(guard, change) for guard, changes in sorted(RETIRE_GUARD_CASES.items()) for change in changes]


def test_every_retire_guard_has_a_case():
    assert set(RETIRE_GUARD_CASES) == {name for name, _sql in msc.RETIRE_GUARDS}
    assert all(RETIRE_GUARD_CASES.values())


@pytest.mark.parametrize(
    "guard, change",
    RETIRE_CASES,
    ids=[f"{guard}-{change.__name__.removeprefix('_r_')}" for guard, change in RETIRE_CASES],
)
def test_the_retire_refuses_a_row_that_fails_one_guard_and_only_that_guard_stops_it(w, guard, change):
    k = _retire_world(w)
    p = _planned(w, k["fork"])
    assert p.decision == msc.Decision("RETIRE", "pinned_duplicate", k["twin"])
    params = msc.retire_params(p, p.facts.match_date + timedelta(days=10), 96)
    with w.cur() as cur:
        cur.execute(msc.RETIRE_SQL, params)
        assert [r["id"] for r in cur.fetchall()] == [k["fork"]]
    w.conn.rollback()

    params.update(change(w, k) or {})
    before = w.fingerprint()
    with w.cur() as cur:
        cur.execute(msc.RETIRE_SQL, params)
        assert cur.fetchall() == []
    w.conn.commit()
    assert w.fingerprint() == before

    without = msc.retire_sql([g for g in msc.RETIRE_GUARDS if g[0] != guard])
    with w.cur() as cur:
        cur.execute(without, params)
        assert [r["id"] for r in cur.fetchall()] == [k["fork"]]
    w.conn.rollback()


# ── drift between the plan and the lock ───────────────────────────────


def _two_writes(w):
    (d,) = w.drop(("Al", "Bo", "111"))
    w.prediction(d)
    k = w.fork()
    return d, k


def _touch(w, row):
    return lambda: w.exec("UPDATE matches SET venue = 'Meta APEX' WHERE id = %s", row)


@pytest.mark.parametrize(
    "what",
    ["the delete row is touched", "the delete row gains a rec", "the delete row is gone", "the retire row is touched"]
    + ["the twin moves", "the twin is no longer finished", "the pinning rec is re-opened", "a new write row appears"],
)
def test_a_change_between_the_plan_and_the_lock_writes_nothing(w, caplog, what):
    d, k = _two_writes(w)
    changes = {
        "the delete row is touched": _touch(w, d),
        "the delete row gains a rec": lambda: w.rec(None, d, "void"),
        "the delete row is gone": lambda: w.exec("DELETE FROM matches WHERE id = %s", d),
        "the retire row is touched": _touch(w, k["fork"]),
        "the twin moves": lambda: w.quiet(
            "UPDATE matches SET match_date = match_date + interval '5 minutes' WHERE id = %s", k["twin"]
        ),
        "the twin is no longer finished": lambda: w.quiet(
            "UPDATE matches SET status = 'postponed' WHERE id = %s", k["twin"]
        ),
        "the pinning rec is re-opened": lambda: w.exec(
            "UPDATE betting_recommendations SET status = 'pending' WHERE id = %s", k["rec"]
        ),
        "a new write row appears": lambda: w.drop(("Gi", "Ha", "333"), event="601", kickoff=CARD - timedelta(days=2)),
    }
    state = {}

    def before_write():
        changes[what]()
        state["before"] = w.fingerprint()

    with caplog.at_level(logging.ERROR, logger=LOG):
        out = w.run(apply=True, before_write=before_write)
    assert out.code == 1 and "changed since plan" in out.cause and "the next run retries" in out.cause
    assert (out.deleted, out.retired) == (0, 0) and w.fingerprint() == state["before"]
    assert w.archives() == []  # it stopped before the archive: nothing to tell apart later
    assert "ROLLED BACK — nothing committed" in caplog.text


def test_the_run_after_a_drift_plans_afresh_and_writes(w):
    d, k = _two_writes(w)
    out = w.run(apply=True, before_write=_touch(w, d))
    assert out.code == 1
    out = w.run(apply=True)  # the touched row now waits for the next dump; the other write goes through
    assert out.code == 0 and counts(out) == plan(retire=1, wait=1) and (out.deleted, out.retired) == (0, 1)
    assert w.match(d) is not None and w.match(k["fork"])["status"] == "cancelled"


def test_a_held_row_that_changes_between_the_plan_and_the_lock_does_not_stop_the_writes(w):
    d, k = _two_writes(w)
    lost = w.row("Ed", "Fy", CARD)
    out = w.run(apply=True, before_write=lambda: w.exec("DELETE FROM matches WHERE id = %s", lost))
    assert out.code == 3 and (out.deleted, out.retired) == (1, 1)  # the exit code is the plan's; tomorrow it is 0
    assert w.run(apply=True).code == 0


# ── the caps ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("apply", [False, True])
def test_a_card_that_empties_trips_the_per_card_cap_and_nothing_of_either_kind_is_written(w, caplog, apply):
    w.drop(*[(f"H{i}", f"A{i}", str(100 + i)) for i in range(7)], event="600")
    w.drop(("Gi", "Ha", "333"), event="601")
    w.fork()
    before = w.fingerprint()
    with caplog.at_level(logging.ERROR, logger=LOG):
        out = w.run(apply=apply)
    assert out.code == 2 and counts(out) == plan(delete=8, retire=1) and w.fingerprint() == before
    assert out.cause == "over a cap: 7 deletes on card 600 is over --max-deletes-per-card 6"
    assert "nothing of either kind is written; review the plan; run once by hand with the cap raised" in caplog.text
    assert w.archives() == []
    if apply:  # the one-off the ERROR line names
        out = w.run(apply=True, max_deletes_per_card=7)
        assert out.code == 0 and (out.deleted, out.retired) == (8, 1)


def test_a_backlog_over_several_cards_is_within_the_per_card_cap(w):
    for n in range(3):
        w.drop(*[(f"H{n}{i}", f"A{n}{i}", f"{n}0{i}") for i in range(6)], event=f"60{n}")
    out = w.run(apply=True)
    assert out.code == 0 and out.deleted == 18


@pytest.mark.parametrize(
    "caps, cause",
    [({"max_deletes": 1}, "2 deletes is over --max-deletes 1")]
    + [({"max_retires": 0}, "1 retires is over --max-retires 0")],
)
def test_the_total_caps(w, caps, cause):
    w.drop(("Al", "Bo", "111"), event="600")
    w.drop(("Gi", "Ha", "333"), event="601")
    w.fork()
    before = w.fingerprint()
    for apply in (False, True):
        out = w.run(apply=apply, **caps)
        assert out.code == 2 and out.cause == f"over a cap: {cause}" and w.fingerprint() == before


def test_over_a_cap_outranks_an_anomaly(w):
    w.drop(("Al", "Bo", "111"))
    w.row("Ed", "Fy", CARD)
    assert w.run(max_deletes=0).code == 2 and w.run(apply=True, max_deletes=0).code == 2


# ── the backup precondition ───────────────────────────────────────────


def _b2(monkeypatch, states: dict[str, tuple[str, str]]) -> list[str]:
    """BACKUP_S3_BUCKET set, and what B2 answers for each dump file name."""
    monkeypatch.setenv("BACKUP_S3_BUCKET", "auspex-backups")
    asked: list[str] = []
    monkeypatch.setattr(bp, "make_s3_client", lambda endpoint: object())

    def check(s3, bucket, key, size):
        assert (bucket, size) == ("auspex-backups", len(b"PGDMP not really")) and key.startswith("postgres/")
        asked.append(key.rsplit("/", 1)[1])
        return states[asked[-1]]

    monkeypatch.setattr(bp, "check_remote_copy", check)
    return asked


def _only_dump(w) -> Path:
    (path,) = w.backups.glob("*.dump")
    return path


def _refused(w, caplog, why):
    """The apply exits 4 with nothing written and says why; the dry run says the same and exits as if all were well."""
    before = w.fingerprint()
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True)
    assert out.code == 4 and out.cause.startswith("backup precondition: ") and why in out.cause, out.cause
    assert w.fingerprint() == before and w.archives() == []
    assert (
        f"BACKUP refused: {out.cause.removeprefix('backup precondition: ')} — nothing written (exit 4)" in caplog.text
    )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=LOG):
        dry = w.run()
    assert (
        dry.code == 0
        and counts(dry) == plan(delete=1)
        and "BACKUP would refuse: " in caplog.text
        and why in caplog.text
    )


def test_no_backup_directory_is_exit_4(w, caplog):
    w.drop(("Al", "Bo"))
    shutil.rmtree(w.backups)
    _refused(w, caplog, "cannot read the backup directory")


def test_no_dump_of_this_database_is_exit_4(w, caplog):
    w.drop(("Al", "Bo"))
    _only_dump(w).unlink()
    w.dump(db="betting_system")  # another database's dump is not ours
    (w.backups / "fixture_orphans_mma_20261102T043520Z.jsonl.gz").write_bytes(b"")
    _refused(w, caplog, f"no dump of {w.db} in")


def test_a_dump_older_than_the_limit_is_exit_4(w, caplog):
    w.drop(("Al", "Bo"))
    _only_dump(w).unlink()
    w.dump(age_hours=30.5)
    _refused(w, caplog, "h old, over the 30 h limit")
    assert w.run(apply=True, max_backup_age_hours=31).code == 0  # the limit is the flag's


def test_a_dump_stamped_after_the_clock_is_exit_4(w, caplog):
    w.drop(("Al", "Bo"))
    _only_dump(w).unlink()
    w.dump(age_hours=-2)
    _refused(w, caplog, "is stamped after the clock")


def test_an_unverified_b2_copy_is_exit_4_and_older_dumps_are_not_tried(w, caplog, monkeypatch):
    w.drop(("Al", "Bo"))
    older = w.dump(age_hours=9)
    newest = _only_dump_named(w, exclude=older)
    asked = _b2(
        monkeypatch,
        {newest.name: (bp.UNVERIFIED, "s3://… is 12 bytes, the local file 16"), older.name: (bp.VERIFIED, "ok")},
    )
    _refused(w, caplog, f"the B2 copy of {newest.name} is not verified")
    assert set(asked) == {newest.name}


def _only_dump_named(w, exclude: Path) -> Path:
    (path,) = [p for p in w.backups.glob("*.dump") if p != exclude]
    return path


def test_a_dump_b2_does_not_hold_yet_is_skipped_for_the_next_verified_one(w, caplog, monkeypatch):
    (d,) = w.drop(("Al", "Bo"))
    older = w.dump(age_hours=9)  # last night's, verified; the newest is still uploading
    newest = _only_dump_named(w, exclude=older)
    asked = _b2(monkeypatch, {newest.name: (bp.MISSING, "HEAD … 404"), older.name: (bp.VERIFIED, "16 bytes at s3://…")})
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True)
    assert out.code == 0 and out.deleted == 1 and w.match(d) is None and asked == [newest.name, older.name]
    warnings = tool_log(caplog)
    assert len(warnings) == 1 and f"BACKUP {newest.name} has no B2 copy yet" in warnings[0]
    assert f"BACKUP ok: {older.name}, 9.0 h old, B2 copy verified" in caplog.text


def test_the_soak_is_measured_against_the_dump_that_was_accepted(w, monkeypatch):
    (d,) = w.drop(("Al", "Bo"))
    w.age(d, to=datetime.now(timezone.utc) - timedelta(hours=7))  # after last night's dump, before the newest
    older = w.dump(age_hours=9)
    newest = _only_dump_named(w, exclude=older)
    _b2(monkeypatch, {newest.name: (bp.MISSING, "HEAD … 404"), older.name: (bp.VERIFIED, "ok")})
    out = w.run(apply=True)
    assert out.code == 0 and counts(out) == plan(wait=1) and w.match(d) is not None
    _b2(monkeypatch, {newest.name: (bp.VERIFIED, "ok"), older.name: (bp.VERIFIED, "ok")})
    out = w.run(apply=True)
    assert out.code == 0 and out.deleted == 1


def test_no_dump_in_b2_at_all_is_exit_4(w, caplog, monkeypatch):
    w.drop(("Al", "Bo"))
    _b2(monkeypatch, {_only_dump(w).name: (bp.MISSING, "HEAD … 404")})
    _refused(w, caplog, "none of the 1 local dump(s)")


def test_an_s3_client_that_cannot_be_made_is_exit_4(w, caplog, monkeypatch):
    w.drop(("Al", "Bo"))
    monkeypatch.setenv("BACKUP_S3_BUCKET", "auspex-backups")

    def no_boto(endpoint):
        raise ImportError("No module named 'boto3'")

    monkeypatch.setattr(bp, "make_s3_client", no_boto)
    _refused(w, caplog, "could not create the S3 client: ImportError")


def test_a_b2_call_that_hangs_is_exit_4_long_before_the_dags_kill(w, caplog, monkeypatch):
    w.drop(("Al", "Bo"))
    release = threading.Event()
    monkeypatch.setenv("BACKUP_S3_BUCKET", "auspex-backups")
    monkeypatch.setattr(bp, "make_s3_client", lambda endpoint: object())
    monkeypatch.setattr(bp, "check_remote_copy", lambda *a: (release.wait(30), (bp.VERIFIED, "late"))[1])
    monkeypatch.setattr(msc, "BACKUP_CHECK_DEADLINE_SECONDS", 0.3)
    try:
        started = time.monotonic()
        _refused(w, caplog, "the backup check did not answer within 0.3 s")
        assert time.monotonic() - started < 10
    finally:
        release.set()


def test_the_backup_is_not_needed_when_nothing_is_to_be_written(w):
    w.row("Ed", "Fy", CARD)
    shutil.rmtree(w.backups)
    out = w.run(apply=True)
    assert out.code == 3 and counts(out) == plan(anomaly=1)


def test_a_backup_refusal_outranks_an_anomaly(w):
    w.drop(("Al", "Bo"))
    w.row("Ed", "Fy", CARD)
    _only_dump(w).unlink()
    assert w.run(apply=True).code == 4 and w.run().code == 3


def test_the_dumps_age_is_measured_from_the_real_clock_never_from_as_of(w, caplog):
    """--as-of moves the staleness floor, not the clock a backup is judged by: an apply run "as of three days
    ago" must not take an 80-hour-old dump for an 8-hour-old one and write on it."""
    (d,) = w.drop(("Al", "Bo"))
    _only_dump(w).unlink()
    w.dump(age_hours=80)
    as_of = datetime.now(timezone.utc) - timedelta(days=3)
    before = w.fingerprint()
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True, as_of=as_of)
    assert counts(out) == plan(delete=1)  # the row is stale as of then, too
    assert out.code == 4 and "is 80.0 h old, over the 30 h limit" in out.cause
    assert w.fingerprint() == before and w.match(d) is not None and w.archives() == []
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=LOG):
        assert w.run(as_of=as_of).code == 0  # the dry run says the same, for information
    assert "BACKUP would refuse: " in caplog.text and "is 80.0 h old" in caplog.text


def test_an_anomaly_still_exits_3_when_every_planned_write_waits_for_the_backup(w, caplog):
    (d,) = w.drop(("Al", "Bo", "111"), age=False)  # cancelled after the dump: it waits
    lost = w.row("Ed", "Fy", CARD)  # scheduled_no_result
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True)
    assert counts(out) == plan(wait=1, anomaly=1) and (out.deleted, out.retired) == (0, 0)
    assert out.code == 3 and out.cause == "1 anomaly held"  # nothing was written, and the anomaly still pages
    assert "DONE deleted=0 retired=0 (every planned write waits for the next backup)" in caplog.text
    assert w.match(d) is not None and w.match(lost)["status"] == "scheduled" and w.archives() == []


def test_no_network_call_is_made_inside_a_transaction(w, monkeypatch):
    w.drop(("Al", "Bo"))
    seen = []
    real = msc.find_backup

    def spy(*args):
        seen.append(w.conn.info.transaction_status == psycopg2.extensions.TRANSACTION_STATUS_IDLE)
        return real(*args)

    monkeypatch.setattr(msc, "find_backup", spy)
    assert w.run().code == 0 and w.run(apply=True).code == 0 and seen == [True, True]


# ── the soak ──────────────────────────────────────────────────────────


def test_a_row_cancelled_after_the_last_dump_waits_for_the_next_one(w, caplog):
    (d,) = w.drop(("Al", "Bo", "111"), age=False)  # cancelled just now: no dump holds it as it is
    k = w.fork()
    w.exec("UPDATE matches SET venue = 'Meta APEX' WHERE id = %s", k["fork"])
    before = w.fingerprint()
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True)
    assert out.code == 0 and counts(out) == plan(wait=2) and (out.deleted, out.retired) == (0, 0)
    assert decision(out, d) == ("WAIT", "backup_soak") and w.fingerprint() == before and w.archives() == []
    assert "cancelled -> WAIT backup_soak" in caplog.text
    assert "PLAN delete=0 retire=0 keep=0 acked=0 wait=2 anomaly=0 (after the backup soak)" in caplog.text
    assert not tool_log(caplog)  # a wait is not an anomaly
    assert counts(w.run()) == plan(wait=2)  # the dry run shows the same plan

    time.sleep(1.1)  # the next dump is taken: its stamp (whole seconds) is after the change
    w.dump(age_hours=0)
    out = w.run(apply=True)
    assert out.code == 0 and (out.deleted, out.retired) == (1, 1)


# ── the archive ───────────────────────────────────────────────────────


def test_the_archive_is_on_disk_complete_and_pending_before_the_first_write(w, monkeypatch):
    (d,) = w.drop(("Al", "Bo", "111"))
    w.prediction(d)
    w.features(d, 2)
    k = w.fork()
    seen = {}
    real = msc.run_delete

    def spy(cur, rows, *args):
        (pending,) = [p for p in w.backups.iterdir() if p.name.endswith(".pending")]
        seen["name"] = pending.name
        seen["lines"] = read_archive(pending)
        cur.execute("SELECT status FROM matches WHERE id = ANY(%s::uuid[]) ORDER BY status", ([d, k["fork"]],))
        seen["statuses"] = [r["status"] for r in cur.fetchall()]
        return real(cur, rows, *args)

    monkeypatch.setattr(msc, "run_delete", spy)
    out = w.run(apply=True)
    assert out.code == 0 and seen["statuses"] == ["cancelled", "scheduled"]  # nothing written yet
    assert sorted(ln["table"] for ln in seen["lines"]) == ["features_cache"] * 2 + ["matches"] * 2 + ["predictions"]
    assert {(ln["row"]["id"], ln["action"]) for ln in seen["lines"] if ln["table"] == "matches"} == {
        (d, "DELETE"),
        (k["fork"], "RETIRE"),
    }
    assert seen["name"] == out.archive.name + ".pending" and w.archives() == [out.archive.name]
    assert read_archive(out.archive) == seen["lines"]  # the committed archive is that same file, renamed
    assert out.archive.name.startswith("mma_stale_bout_cleanup_") and f"_{os.getpid()}.jsonl.gz" in out.archive.name


def test_the_archive_and_its_directory_are_fsynced_before_the_first_write_and_again_after_the_rename(w, monkeypatch):
    """The archive is the reversal record: after a power loss it must be on disk whenever the rows are gone. So
    the file is fsynced, then its directory (the new name), both BEFORE the first write statement; and the
    directory once more after COMMIT, when the name loses .pending."""
    w.drop(("Al", "Bo", "111"))
    synced: list[str] = []
    real_fsync = os.fsync

    def fsync(fd):
        st = os.fstat(fd)
        for p in [w.backups, *w.backups.iterdir()]:
            if os.path.samestat(st, os.stat(p)):
                synced.append("directory" if p == w.backups else p.name.rsplit(".", 1)[-1])
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    at_first_write = {}
    real_delete = msc.run_delete

    def spy(cur, rows, *args):
        at_first_write["synced"] = list(synced)
        return real_delete(cur, rows, *args)

    monkeypatch.setattr(msc, "run_delete", spy)
    assert w.run(apply=True).code == 0
    assert at_first_write["synced"] == ["pending", "directory"]
    assert synced == ["pending", "directory", "directory"]


def test_an_archive_name_that_is_taken_stops_the_run_and_the_file_is_left_alone(w, monkeypatch, caplog):
    w.drop(("Al", "Bo"))
    taken = w.backups / "mma_stale_bout_cleanup_20261128T074000Z_1.jsonl.gz.pending"
    taken.write_text("another run's")
    monkeypatch.setattr(msc, "archive_path", lambda backup_dir: taken)
    before = w.fingerprint()
    with caplog.at_level(logging.ERROR, logger=LOG):
        out = w.run(apply=True)
    assert out.code == 1 and "FileExistsError" in out.cause and w.fingerprint() == before
    assert taken.read_text() == "another run's" and w.archives() == [taken.name]  # not renamed, not overwritten
    assert out.archive is None and "ARCHIVE of the rolled-back attempt" not in caplog.text


def _catalog_children(w) -> dict[str, str]:
    """{table: column} for every ON DELETE CASCADE reference onto matches(id) in THIS database's catalog."""
    rows = w.q(
        """
        SELECT c.conrelid::regclass::text AS tbl, a.attname AS col
          FROM pg_constraint c
          JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = c.conkey[1]
         WHERE c.contype = 'f' AND c.confrelid = 'matches'::regclass AND c.confdeltype = 'c'
        """
    )
    return {r["tbl"]: r["col"] for r in rows}


def test_the_archive_is_complete_against_this_databases_foreign_key_catalog(w):
    (d,) = w.drop(("Al", "Bo", "111"))
    (keep,) = w.drop(("Gi", "Ha", "333"), event="601", age=False)  # a second dropped row that waits: not archived
    for row in (d, keep):
        w.prediction(row)
        w.odds(row, 2)
        w.snapshots(row, 2)
        w.features(row, 2)
        w.exec("INSERT INTO weather (match_id, source) VALUES (%s, 'test')", row)
        w.exec("INSERT INTO match_weather (match_id, data_kind) VALUES (%s, 'unknown')", row)
        w.exec("INSERT INTO match_stats (match_id, team_id) VALUES (%s, %s)", row, w.f["Al"])
        w.exec("INSERT INTO nhl_match_stats (match_id) VALUES (%s)", row)
    # a table this tool has never heard of, and one below it: both are the delete's, by the catalog
    w.exec(
        "CREATE TABLE zz_notes (id serial PRIMARY KEY, note text, "
        "match_id uuid REFERENCES matches(id) ON DELETE CASCADE)"
    )
    w.exec(
        "CREATE TABLE zz_marks (id serial PRIMARY KEY, mark text, "
        "note_id int REFERENCES zz_notes(id) ON DELETE CASCADE)"
    )
    for row in (d, keep):
        w.exec("INSERT INTO zz_notes (match_id, note) VALUES (%s, 'a'), (%s, 'b')", row, row)
    w.exec("INSERT INTO zz_marks (note_id, mark) SELECT id, 'x' FROM zz_notes")

    children = _catalog_children(w)
    assert {"features_cache", "odds", "odds_snapshots", "predictions", "zz_notes", "nfl_injury_reports"} <= set(
        children
    )
    expected = {t: w.q(f"SELECT * FROM {t} WHERE {col} = %s", d) for t, col in children.items()}
    expected["zz_marks"] = w.q(
        "SELECT m.* FROM zz_marks m JOIN zz_notes n ON n.id = m.note_id WHERE n.match_id = %s", d
    )
    assert sum(len(v) for v in expected.values()) == 1 + 2 + 2 + 2 + 1 + 1 + 1 + 1 + 2 + 2

    out = w.run(apply=True)
    assert out.code == 0 and out.deleted == 1 and counts(out) == plan(delete=1, wait=1)
    lines = read_archive(out.archive)
    assert lines[0]["table"] == "matches" and lines[0]["row"]["id"] == d
    for table, rows in expected.items():
        archived = [ln["row"] for ln in lines if ln["table"] == table]
        want = json.loads(json.dumps(rows, default=msc._jsonable))
        assert sorted(map(msc._j, archived)) == sorted(map(msc._j, want)), table
    assert len(lines) == 1 + sum(len(v) for v in expected.values())  # and nothing of the row that waits
    assert [ln["via"] for ln in lines if ln["table"] == "zz_marks"] == ["zz_notes.match_id > zz_marks.note_id"] * 2
    for table, col in children.items():
        assert w.q(f"SELECT 1 FROM {table} WHERE {col} = %s", d) == []
        assert len(w.q(f"SELECT 1 FROM {table} WHERE {col} = %s", keep)) == len(expected[table]), table
    assert len(w.q("SELECT 1 FROM zz_marks")) == 2  # the waiting row's marks


def _reverse(w, archive: Path):
    """OPERATIONS.md, "The archive, and reversing a run", to the letter: every line back in file order, each row
    with its own id, through the statement that section gives; a RETIRE by its UPDATE."""
    with w.cur() as cur:
        for line in read_archive(archive):
            if line["table"] == "matches" and line["action"] == "RETIRE":
                cur.execute(
                    "UPDATE matches SET status = %s, metadata = metadata - 'orphan_of' - 'orphan_note' WHERE id = %s",
                    (line["row"]["status"], line["row"]["id"]),
                )
            else:
                table = psycopg2.extensions.quote_ident(line["table"], cur)
                cur.execute(
                    f"INSERT INTO {table} SELECT * FROM jsonb_populate_record(NULL::{table}, %s::jsonb)",
                    (json.dumps(line["row"]),),
                )
    w.conn.commit()


def _documented_reinsert() -> str:
    """The re-insert statement as OPERATIONS.md, "The archive, and reversing a run", prints it (step 2)."""
    text = (REPO / "OPERATIONS.md").read_text(encoding="utf-8")
    section = text[text.index("### The archive, and reversing a run") :]
    found = re.search(r"`(INSERT INTO <table> SELECT \* FROM jsonb_populate_record\(.*?\))`", section, re.S)
    assert found, "the runbook no longer prints the re-insert statement"
    return " ".join(found.group(1).split())


def test_the_documented_reinsert_statement_survives_an_apostrophe(w):
    """The runbook's statement, filled in by text substitution and sent as it stands (no driver parameters), for
    an archive of a real run whose rows hold a single quote. With the row json in a '...' literal the first such
    row was a syntax error, and psql swallowed what followed it."""
    (d,) = w.drop(("Al", "Bo", "111"))
    w.prediction(d)
    w.odds(d, 2)
    w.snapshots(d, 2)
    w.features(d)
    w.exec("UPDATE odds SET bookmaker = %s WHERE id = (SELECT min(id::text)::uuid FROM odds)", "Paddy's Book")
    w.exec("UPDATE matches SET venue = %s WHERE id = %s", "Bojangles' Coliseum", d)
    w.age(d)
    before = w.fingerprint()
    out = w.run(apply=True)
    assert out.code == 0 and (out.deleted, out.retired) == (1, 0) and w.match(d) is None
    lines = read_archive(out.archive)
    assert sum("'" in json.dumps(line["row"]) for line in lines) == 2
    template = _documented_reinsert()
    with w.cur() as cur:
        for line in lines:
            row_json = json.dumps(line["row"], ensure_ascii=False)
            cur.execute(template.replace("<table>", line["table"]).replace("<row json>", row_json))
    w.conn.commit()
    assert w.fingerprint() == before


def _without(fingerprint: str, row_id: str, column: str) -> list:
    tables = json.loads(fingerprint)
    for rows in tables:
        for row in rows:
            if row.get("id") == row_id:
                row.pop(column, None)
    return tables


def test_a_reversed_run_is_planned_again_unless_its_rows_are_held_on_the_ack_list(w, caplog):
    """A delete or a label undone by hand leaves the row exactly as the tool found it, so the next run plans it
    again: the reversed delete at once (its archived updated_at is old), the reversed label after one night of
    soak. Until the ack list could hold a WRITE there was no way to keep such a row but to leave the DAG paused."""
    (d,) = w.drop(("Al", "Bo", "111"))
    for version in ("v1", "v2"):
        w.prediction(d, version)
    w.odds(d, 3)
    w.snapshots(d, 4)
    w.features(d, 2)
    w.exec("INSERT INTO match_stats (match_id, team_id, possession) VALUES (%s, %s, 55.5)", d, w.f["Al"])
    k = w.fork()
    before = w.fingerprint()
    out = w.run(apply=True)
    assert out.code == 0 and (out.deleted, out.retired) == (1, 1) and w.match(d) is None

    _reverse(w, out.archive)
    # everything is back as it was, to the value; only the un-retired row's updated_at moved (the UPDATE's trigger)
    assert _without(w.fingerprint(), k["fork"], "updated_at") == _without(before, k["fork"], "updated_at")
    assert w.children(d) == {"predictions": 2, "odds": 3, "odds_snapshots": 4, "features_cache": 2}

    again = w.run()  # an unchanged row is planned again
    (p_delete,) = [p for p in again.plan if p.facts.id == d]
    (p_retire,) = [p for p in again.plan if p.facts.id == k["fork"]]
    assert p_delete.decision == msc.Decision("DELETE", "dropped_from_card")
    assert p_retire.classified == msc.Decision("RETIRE", "pinned_duplicate", k["twin"])
    assert p_retire.decision.action == "WAIT"  # touched today: one more night, then labelled again

    # the hold: each row under the reason its ROW line prints
    acks = {
        d: msc.Ack(d, "dropped_from_card", "restored from the archive on 11-29: ESPN re-listed the bout; reviewed"),
        k["fork"]: msc.Ack(k["fork"], "pinned_duplicate", "un-retired on 11-29: the twin is another fight; reviewed"),
    }
    state = w.fingerprint()
    with caplog.at_level(logging.INFO, logger=LOG):
        held = w.run(apply=True, acks=acks)
    assert held.code == 0 and counts(held) == plan(acked=2) and (held.deleted, held.retired) == (0, 0)
    assert w.fingerprint() == state and w.archives() == [out.archive.name]
    assert f"ROW {d} Al v Bo {CARD:%Y-%m-%dT%H:%MZ} cancelled -> KEEP acked (dropped_from_card)" in caplog.text
    assert f"scheduled -> KEEP acked (pinned_duplicate) twin={k['twin']}" in caplog.text
    assert not tool_log(caplog)  # held by a person: INFO, exit 0, no stale-ack warning

    # without the hold the next apply undoes the reversal: why the section says to pause the DAG first
    undone = w.run(apply=True)
    assert undone.deleted == 1 and w.match(d) is None and decision(undone, k["fork"]) == ("WAIT", "backup_soak")


def test_a_reversed_delete_listed_under_the_wrong_reason_is_held_and_reported_not_deleted_again(w, caplog, monkeypatch):
    """A listed row is never written, whatever reason it is listed under: under a reason that is not its write's
    own it is ANOMALY ack_mismatch (exit 3), naming the reason to list it under."""
    (d,) = w.drop(("Al", "Bo", "111"))
    w.prediction(d)
    k = w.fork()
    out = w.run(apply=True)
    assert out.code == 0 and (out.deleted, out.retired) == (1, 1) and w.match(d) is None
    _reverse(w, out.archive)
    w.age(k["fork"])  # the un-retired row, a night later: past the soak
    state = w.fingerprint()

    acks = {
        d: msc.Ack(d, "cancel_unproven", "restored from the archive on 11-29: keep; reviewed"),
        k["fork"]: msc.Ack(k["fork"], "dropped_from_card", "un-retired on 11-29: keep; reviewed"),
    }
    sent = []
    monkeypatch.setattr(msc.telegram_notify, "send_plain_text", lambda text: sent.append(text) or "sent")
    with caplog.at_level(logging.INFO, logger=LOG):
        held = w.run(apply=True, acks=acks)
    msc.notify(held, True, 96)
    assert held.code == 3 and (held.deleted, held.retired) == (0, 0)
    assert counts(held) == plan(anomaly=2)
    assert w.fingerprint() == state and w.archives() == [out.archive.name]  # nothing written, no second archive
    assert decision(held, d) == ("ANOMALY", "ack_mismatch")
    assert decision(held, k["fork"]) == ("ANOMALY", "ack_mismatch")
    errors = tool_log(caplog, logging.ERROR)
    assert any(f"ROW {d}" in e and "correct its reason in the ack list to dropped_from_card" in e for e in errors)
    assert any(f"ROW {k['fork']}" in e and "to pinned_duplicate" in e for e in errors)
    assert len(sent) == 1 and d[:8] in sent[0] and k["fork"][:8] in sent[0] and "ack_mismatch" in sent[0]

    # corrected to the reason the ROW line prints: held quietly
    fixed = {
        d: msc.Ack(d, "dropped_from_card", "restored from the archive on 11-29: keep; reviewed"),
        k["fork"]: msc.Ack(k["fork"], "pinned_duplicate", "un-retired on 11-29: keep; reviewed"),
    }
    ok = w.run(apply=True, acks=fixed)
    assert ok.code == 0 and counts(ok) == plan(acked=2) and w.fingerprint() == state
    # removed from the list: the write goes ahead, as before
    gone = w.run(apply=True)
    assert gone.code == 0 and (gone.deleted, gone.retired) == (1, 1) and w.match(d) is None


def test_a_row_held_by_a_mismatched_ack_stays_out_of_the_write_the_lock_re_plans(w, caplog):
    # The write transaction re-plans under the lock with the same ack list: the mismatched row must be held there
    # too, or the plan and the re-plan differ (drift, exit 1) and the other write never lands.
    held, other = w.drop(("Al", "Bo", "111"), ("Ed", "Fy", "112"))
    acks = {held: msc.Ack(held, "redrawn_unproven", "the 11-07 slot; reviewed")}
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True, acks=acks)
    assert out.code == 3 and (out.deleted, out.retired) == (1, 0)
    assert decision(out, held) == ("ANOMALY", "ack_mismatch") and decision(out, other) == (
        "DELETE",
        "dropped_from_card",
    )
    assert w.match(held) is not None and w.match(other) is None
    assert [line["row"]["id"] for line in read_archive(out.archive) if line["table"] == "matches"] == [other]
    assert "changed since plan" not in caplog.text and "ROLLED BACK" not in caplog.text


def test_a_reference_that_does_not_cascade_stops_the_delete_before_any_write(w, caplog):
    # a table nobody told the tool about: neither the classification nor the DELETE's guards know it
    (d,) = w.drop(("Al", "Bo", "111"))
    k = w.fork()
    w.exec("CREATE TABLE zz_tags (id serial PRIMARY KEY, match_id uuid REFERENCES matches(id) ON DELETE SET NULL)")
    w.exec("INSERT INTO zz_tags (match_id) VALUES (%s)", d)
    before = w.fingerprint()
    with caplog.at_level(logging.ERROR, logger=LOG):
        out = w.run(apply=True)
    assert out.code == 1 and "rows that do not cascade reference the delete set: {'zz_tags.match_id': 1}" in out.cause
    assert w.fingerprint() == before and w.one("SELECT match_id::text AS m FROM zz_tags")["m"] == d
    assert w.match(k["fork"])["status"] == "scheduled" and w.archives() == []  # the retire went back with it
    w.exec("DELETE FROM zz_tags")
    assert w.run(apply=True).code == 0  # an unreferenced table of that kind is no obstacle


def test_a_reference_below_a_cascaded_table_that_does_not_cascade_stops_the_delete(w):
    (d,) = w.drop(("Al", "Bo", "111"))
    p = w.prediction(d)
    w.exec(
        "CREATE TABLE zz_reviews (id serial PRIMARY KEY, "
        "prediction_id uuid REFERENCES predictions(id) ON DELETE RESTRICT)"
    )
    w.exec("INSERT INTO zz_reviews (prediction_id) VALUES (%s)", p)
    out = w.run(apply=True)
    assert (
        out.code == 1 and "'predictions.match_id > zz_reviews.prediction_id': 1" in out.cause and w.match(d) is not None
    )


def test_a_cascade_that_loops_back_is_a_catalog_the_tool_refuses(w):
    (d,) = w.drop(("Al", "Bo", "111"))
    w.exec(
        "CREATE TABLE zz_threads (id serial PRIMARY KEY, match_id uuid REFERENCES matches(id) ON DELETE CASCADE, "
        "parent int REFERENCES zz_threads(id) ON DELETE CASCADE)"
    )
    out = w.run(apply=True)
    assert out.code == 1 and "not one this tool was reviewed for" in out.cause and w.match(d) is not None
    k = w.fork()  # a retire deletes nothing, so the catalog does not matter to it
    w.exec("DELETE FROM matches WHERE id = %s", d)
    out = w.run(apply=True)
    assert out.code == 0 and out.retired == 1 and w.match(k["fork"])["status"] == "cancelled"


# ── each gate of the write transaction, on its own ────────────────────


def _gate_world(w):
    (d,) = w.drop(("Al", "Bo", "111"))
    w.prediction(d)
    k = w.fork()
    k["delete"] = d
    k["bystander"] = w.finished("Ed", "Fy", CARD + timedelta(days=2))
    k["bystander_rec"] = w.rec(w.prediction(k["bystander"]), k["bystander"], "won")
    k["history"] = w.history(k["bystander"])
    k["upcoming"] = w.row("Gi", "Ha", NOW + timedelta(days=7))
    return k


def _rolled_back(w, out, before, caplog, why):
    assert out.code == 1 and why in out.cause, out.cause
    assert (out.deleted, out.retired) == (0, 0) and w.fingerprint() == before
    (left,) = w.archives()  # the archive of the attempt says what it is
    assert left.endswith(".jsonl.gz.rolledback") and out.archive.name == left
    assert f"ARCHIVE of the rolled-back attempt: {out.archive} (nothing it lists was written)" in caplog.text
    assert "ROLLED BACK — nothing committed" in caplog.text and "DONE" not in caplog.text


def _after_the_writes(monkeypatch, extra):
    """Run `extra(cur)` inside the write transaction, after the last RETIRE and before the gates."""
    real = msc.run_retire

    def then(cur, p, *args):
        out = real(cur, p, *args)
        extra(cur)
        return out

    monkeypatch.setattr(msc, "run_retire", then)


@pytest.mark.parametrize(
    "what, statement, why",
    [
        (
            "a rec row changes",
            "UPDATE betting_recommendations SET actual_result = 'lost' WHERE id = %(bystander_rec)s",
            "a betting_recommendations row changed",
        ),
        (
            "a rec is re-pointed",
            "UPDATE betting_recommendations SET match_id = %(twin)s WHERE id = %(bystander_rec)s",
            "a betting_recommendations row changed",
        ),
        (
            "a history row is lost",
            "DELETE FROM betting_history WHERE id = %(history)s",
            "betting_history went 1 -> 0 rows",
        ),
        (
            "a history row is unlinked",
            "UPDATE betting_history SET match_id = NULL WHERE id = %(history)s",
            "betting_history rows without a match went 0 -> 1",
        ),
        (
            "a finished bout stops being finished",
            "UPDATE matches SET status = 'scheduled' WHERE id = %(bystander)s",
            "finished MMA bouts went 2 -> 1",
        ),
        (
            "another bout is deleted",
            "DELETE FROM matches WHERE id = %(upcoming)s",
            "MMA bouts fell by 2, the plan deletes 1",
        ),
    ],
)
def test_a_write_the_plan_did_not_make_rolls_everything_back(w, monkeypatch, caplog, what, statement, why):
    k = _gate_world(w)
    _after_the_writes(monkeypatch, lambda cur: cur.execute(statement, k))
    before = w.fingerprint()
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True)
    _rolled_back(w, out, before, caplog, why)


def test_the_gates_pass_untouched(w):
    k = _gate_world(w)
    out = w.run(apply=True)
    assert out.code == 0 and (out.deleted, out.retired) == (1, 1) and w.match(k["bystander"])["status"] == "finished"


REC_GATE_COLUMNS = [  # every value column of the "no rec is rewritten" fingerprint: (column, a different value)
    ("match_id", "%(twin)s"),
    ("prediction_id", "NULL"),
    ("status", "'pending'"),
    ("profit_loss", "123.45"),
    ("actual_result", "'lost'"),
    ("settled_at", "NOW() - interval '1 day'"),
]


@pytest.mark.parametrize("column, value", REC_GATE_COLUMNS, ids=[c for c, _v in REC_GATE_COLUMNS])
def test_the_rec_gate_reads_every_column_the_design_names(w, monkeypatch, caplog, column, value):
    """One column of one rec changes inside the write transaction, and nothing else (the table's own triggers
    are off, so no other column moves with it): the gate must see it, column by column. A fingerprint narrowed
    by one column would let a write that re-opens, re-settles or re-points a rec through."""
    k = _gate_world(w)
    w.exec("ALTER TABLE betting_recommendations DISABLE TRIGGER USER")
    statement = f"UPDATE betting_recommendations SET {column} = {value} WHERE id = %(bystander_rec)s"
    _after_the_writes(monkeypatch, lambda cur: cur.execute(statement, k))
    before = w.fingerprint()
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True)
    _rolled_back(w, out, before, caplog, "a betting_recommendations row changed")


def test_the_rec_fingerprint_names_the_seven_columns():
    columns = ["id"] + [c for c, _v in REC_GATE_COLUMNS]
    assert columns == ["id", "match_id", "prediction_id", "status", "profit_loss", "actual_result", "settled_at"]
    assert f"ROW({', '.join('r.' + c for c in columns)})::text" in " ".join(msc.COUNTS_SQL.split())


def test_a_deadlock_is_reported_as_busy_and_the_next_run_retries(w, monkeypatch, caplog):
    """A serialization failure, a lock timeout and a deadlock all mean the same to the operator: another session
    was at these rows, nothing was written, tomorrow's run plans afresh."""
    k = _gate_world(w)
    real = msc.read_counts

    def deadlock(cur):  # the server picks this session as the deadlock victim (SQLSTATE 40P01)
        cur.execute("DO $$ BEGIN RAISE EXCEPTION 'deadlock detected' USING ERRCODE = '40P01'; END $$")

    monkeypatch.setattr(msc, "read_counts", deadlock)
    before = w.fingerprint()
    with caplog.at_level(logging.ERROR, logger=LOG):
        out = w.run(apply=True)
    assert out.code == 1 and (out.deleted, out.retired) == (0, 0) and w.fingerprint() == before
    assert out.cause.startswith("busy / changed since plan; nothing written; the next run retries (deadlock detected")
    assert "ROLLED BACK — nothing committed" in caplog.text and w.archives() == []
    monkeypatch.setattr(msc, "read_counts", real)
    assert w.run(apply=True).code == 0 and w.match(k["delete"]) is None


def test_a_delete_a_guard_refused_rolls_everything_back(w, monkeypatch, caplog):
    _gate_world(w)
    real = msc.delete_params

    def stale(rows, *args):
        params = real(rows, *args)
        params["updated"] = [u - timedelta(seconds=1) for u in params["updated"]]
        return params

    monkeypatch.setattr(msc, "delete_params", stale)
    before = w.fingerprint()
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True)
    _rolled_back(w, out, before, caplog, "the DELETE removed 0 row(s), the plan deletes 1")


def test_a_retire_a_guard_refused_rolls_everything_back_the_delete_included(w, monkeypatch, caplog):
    k = _gate_world(w)
    real = msc.retire_params

    def stale(p, *args):
        return {**real(p, *args), "twin_match_date": CARD}

    monkeypatch.setattr(msc, "retire_params", stale)
    before = w.fingerprint()
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True)
    _rolled_back(w, out, before, caplog, f"the RETIRE of {k['fork']} touched 0 row(s), expected 1")
    assert w.match(k["delete"]) is not None


def test_a_delete_that_leaves_the_planned_row_behind_rolls_everything_back(w, monkeypatch, caplog):
    """The 'nothing still holds a deleted id' gate on its own: a (simulated) faulty DELETE removes another stale
    row and reports the planned id, so every count gate holds."""
    _gate_world(w)
    decoy = w.row("Xa", "Ya", CARD, status="cancelled")  # an anomaly row of its own; MMA, not finished

    def faulty(cur, rows, *args):
        cur.execute("DELETE FROM matches WHERE id = %s", (decoy,))
        return sorted(p.facts.id for p in rows)

    monkeypatch.setattr(msc, "run_delete", faulty)
    before = w.fingerprint()
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True)
    _rolled_back(
        w,
        out,
        before,
        caplog,
        "rows still hold a deleted id after the DELETE: {'matches': 1, 'predictions.match_id': 1}",
    )


def test_an_archive_short_of_the_rows_under_the_lock_stops_before_any_write(w, monkeypatch, caplog):
    _gate_world(w)
    real = msc.write_archive
    ran = []

    def short(cur, archive, writes, reach):
        counts_ = real(cur, archive, writes, reach)
        return {**counts_, "predictions.match_id": counts_["predictions.match_id"] - 1}

    monkeypatch.setattr(msc, "write_archive", short)
    monkeypatch.setattr(msc, "run_delete", lambda *a: ran.append("delete") or [])
    before = w.fingerprint()
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run(apply=True)
    _rolled_back(w, out, before, caplog, "the archive holds")
    assert ran == []  # no write statement ran


def test_a_planned_row_the_archive_cannot_read_stops_the_run(w, monkeypatch):
    _gate_world(w)
    real = msc.write_archive

    def blind(cur, archive, writes, reach):
        ghost = msc.Planned(
            msc.Facts("00000000-0000-4000-8000-0000000000aa", "cancelled", CARD, OLD, w.f["Al"], w.f["Bo"]),
            msc.Decision("DELETE", "dropped_from_card"),
            msc.Decision("DELETE", "dropped_from_card"),
        )
        return real(cur, archive, writes + [ghost], reach)

    monkeypatch.setattr(msc, "write_archive", blind)
    before = w.fingerprint()
    out = w.run(apply=True)
    assert out.code == 1 and "archive: planned row 00000000-0000-4000-8000-0000000000aa is gone" in out.cause
    assert w.fingerprint() == before and w.archives() == []  # never created: nothing to rename


def test_an_unexpected_error_inside_the_transaction_rolls_back_and_is_logged_with_its_traceback(w, monkeypatch, caplog):
    _gate_world(w)

    def bug(cur):
        raise KeyError("recs_md5")

    monkeypatch.setattr(msc, "read_counts", bug)
    before = w.fingerprint()
    with caplog.at_level(logging.ERROR, logger=LOG):
        out = w.run(apply=True)
    assert out.code == 1 and out.cause.startswith("unexpected KeyError") and w.fingerprint() == before
    assert "Traceback" in caplog.text and "ROLLED BACK — nothing committed" in caplog.text and w.archives() == []


class _CommitIsLost:
    """The run's connection, except that COMMIT never returns an answer (the server went away as it was sent)."""

    def __init__(self, conn):
        self._conn = conn

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def commit(self):
        raise psycopg2.OperationalError("server closed the connection unexpectedly")


def test_a_commit_that_fails_leaves_the_archive_pending_and_says_the_outcome_is_unknown(w, caplog):
    k = _gate_world(w)
    with caplog.at_level(logging.ERROR, logger=LOG):
        out = msc.run(_CommitIsLost(w.conn), msc.Options(apply=True, backup_dir=w.backups))
    w.conn.rollback()  # in this simulation the transaction was never committed
    assert out.code == 1 and out.cause.startswith("COMMIT failed (server closed the connection unexpectedly)")
    assert "the outcome is unknown" in out.cause and (out.deleted, out.retired) == (0, 0)
    (left,) = w.archives()  # neither committed nor rolled back: the file says so
    assert left.endswith(".jsonl.gz.pending") and out.archive.name == left
    assert {ln["row"]["id"] for ln in read_archive(out.archive) if ln["table"] == "matches"} == {k["delete"], k["fork"]}
    assert "check whether they still exist" in caplog.text and "DONE" not in caplog.text
    assert w.match(k["delete"]) is not None
    assert w.run(apply=True).code == 0  # the next run plans afresh from what the database holds


def test_a_connection_lost_inside_the_write_transaction_is_reported_as_rolled_back_with_its_cause(
    w, dsn, monkeypatch, caplog
):
    """Postgres restarts, or the backend is killed, between the archive and the COMMIT. The statement raises, and
    then ROLLBACK raises too, on the dead connection. That second error used to escape the handler: the page read
    'InterfaceError: connection already closed', no ROLLED BACK line named the cause, and the archive stayed
    *.pending ('outcome unknown') although COMMIT was never sent."""
    k = _gate_world(w)
    victim = psycopg2.connect(**dsn)  # the run's own connection; w's stays alive to look at the database
    real = msc.run_delete

    def killed(cur, rows, *args):
        pid = victim.info.backend_pid
        w.exec("SELECT pg_terminate_backend(%s)", pid)
        deadline = time.monotonic() + 10
        while w.one("SELECT count(*) AS n FROM pg_stat_activity WHERE pid = %s", pid)["n"]:
            assert time.monotonic() < deadline, "the backend did not go away"
            time.sleep(0.02)
        return real(cur, rows, *args)  # the archive is written; the first write statement meets a dead server

    monkeypatch.setattr(msc, "run_delete", killed)
    before = w.fingerprint()
    try:
        with caplog.at_level(logging.ERROR, logger=LOG):
            out = msc.run(victim, msc.Options(apply=True, backup_dir=w.backups))
    finally:
        victim.close()
    assert out.code == 1 and (out.deleted, out.retired) == (0, 0)
    # the cause is the statement's error (the server went away), not the rollback's
    assert "InterfaceError" not in out.cause and not out.cause.startswith("unexpected"), out.cause
    assert "connection" in out.cause
    errors = tool_log(caplog, logging.ERROR)
    assert any(line.startswith("ROLLBACK itself failed (InterfaceError: connection already closed)") for line in errors)
    assert f"ROLLED BACK — nothing committed: {out.cause}" in errors
    (left,) = w.archives()  # written before the first write, and COMMIT was never sent: rolled back, by name
    assert left.endswith(".jsonl.gz.rolledback") and out.archive.name == left
    assert f"ARCHIVE of the rolled-back attempt: {out.archive} (nothing it lists was written)" in errors
    assert w.fingerprint() == before and w.match(k["delete"]) is not None  # the server rolled it back
    monkeypatch.setattr(msc, "run_delete", real)
    assert w.run(apply=True).code == 0  # the next run plans afresh and goes through


@pytest.mark.parametrize("apply", [False, True])
def test_a_connection_lost_while_the_plan_is_read_is_exit_1_with_its_cause(w, dsn, monkeypatch, caplog, apply):
    """The same dead connection, one phase earlier: the read fails, and so does the ROLLBACK after it. run() must
    still return its exit 1 naming the read's error; it used to raise the rollback's InterfaceError instead."""
    (d,) = w.drop(("Al", "Bo", "111"))
    victim = psycopg2.connect(**dsn)
    real = msc.load_facts

    def killed(cur, *args):
        pid = victim.info.backend_pid
        w.exec("SELECT pg_terminate_backend(%s)", pid)
        deadline = time.monotonic() + 10
        while w.one("SELECT count(*) AS n FROM pg_stat_activity WHERE pid = %s", pid)["n"]:
            assert time.monotonic() < deadline, "the backend did not go away"
            time.sleep(0.02)
        return real(cur, *args)

    monkeypatch.setattr(msc, "load_facts", killed)
    try:
        with caplog.at_level(logging.ERROR, logger=LOG):
            out = msc.run(victim, msc.Options(apply=apply, backup_dir=w.backups))
    finally:
        victim.close()
    assert out.code == 1 and out.plan == [] and out.cause.startswith("reading the plan failed: ")
    assert "InterfaceError" not in out.cause and "connection" in out.cause
    errors = tool_log(caplog, logging.ERROR)
    assert errors[0].startswith("ROLLBACK itself failed (InterfaceError: connection already closed)")
    assert errors[1].startswith("ERROR: reading the plan failed (") and errors[1].endswith("— nothing written")
    assert w.match(d) is not None and w.archives() == []


def test_a_committed_run_whose_archive_cannot_be_renamed_names_the_file_that_is_the_record(w, monkeypatch, caplog):
    k = _gate_world(w)

    def read_only(self):
        raise OSError("Read-only file system")

    monkeypatch.setattr(msc.ArchiveFile, "commit", read_only)
    with caplog.at_level(logging.ERROR, logger=LOG):
        out = w.run(apply=True)
    assert out.code == 1 and out.cause.startswith("committed, but the archive could not be renamed")
    assert (out.deleted, out.retired) == (1, 1) and w.match(k["delete"]) is None  # the writes are in
    (left,) = w.archives()
    assert left.endswith(".jsonl.gz.pending") and f"{out.archive} IS the reversal record" in caplog.text


# ── REPEATABLE READ, locks, a busy database ───────────────────────────


def test_commits_by_another_session_between_the_counts_and_the_gates_do_not_fail_the_run(w, dsn, monkeypatch):
    k = _gate_world(w)
    real = msc.write_archive
    made = {}

    def meanwhile(cur, archive, writes, reach):
        other = psycopg2.connect(**dsn)  # the 15-minute pipeline, committing while the transaction is open
        try:
            with other.cursor(cursor_factory=RealDictCursor) as oc:
                oc.execute(
                    "INSERT INTO betting_recommendations (match_id, bet_type, selection, odds_at_recommendation, "
                    "bookmaker) VALUES (%s, 'moneyline', 'home', 2.0, 'b') RETURNING id::text AS id",
                    (k["bystander"],),
                )
                made["rec"] = oc.fetchone()["id"]
                for status, when in (("scheduled", NOW + timedelta(days=14)), ("finished", NOW - timedelta(hours=3))):
                    oc.execute(
                        "INSERT INTO matches (league_id, home_team_id, away_team_id, match_date, status, season) "
                        "VALUES (%s, %s, %s, %s, %s, '2026') RETURNING id::text AS id",
                        (w.league, w.f["Ed"], w.f["Fy"], when, status),
                    )
                    made[status] = oc.fetchone()["id"]
            other.commit()
        finally:
            other.close()
        return real(cur, archive, writes, reach)

    monkeypatch.setattr(msc, "write_archive", meanwhile)
    out = w.run(apply=True)
    assert out.code == 0 and (out.deleted, out.retired) == (1, 1)
    assert w.match(made["scheduled"]) and w.match(made["finished"])
    assert w.q("SELECT 1 FROM betting_recommendations WHERE id = %s", made["rec"])


def test_a_row_another_session_holds_is_busy_and_the_next_run_goes_through(w, dsn, monkeypatch, caplog):
    d, k = _two_writes(w)
    monkeypatch.setattr(msc, "LOCK_TIMEOUT", "300ms")
    other = psycopg2.connect(**dsn)
    try:
        with other.cursor() as oc:
            oc.execute("SELECT 1 FROM matches WHERE id = %s FOR UPDATE", (d,))
        before = w.fingerprint()
        with caplog.at_level(logging.ERROR, logger=LOG):
            out = w.run(apply=True)
        assert out.code == 1 and out.cause.startswith(
            "busy / changed since plan; nothing written; the next run retries"
        )
        assert w.fingerprint() == before and w.archives() == []
    finally:
        other.rollback()
        other.close()
    out = w.run(apply=True)
    assert out.code == 0 and (out.deleted, out.retired) == (1, 1)


def test_a_twin_another_session_is_writing_is_busy_too(w, dsn, monkeypatch):
    d, k = _two_writes(w)
    monkeypatch.setattr(msc, "LOCK_TIMEOUT", "300ms")
    other = psycopg2.connect(**dsn)
    try:
        with other.cursor() as oc:
            oc.execute("UPDATE matches SET venue = 'x' WHERE id = %s", (k["twin"],))
        out = w.run(apply=True)
        assert out.code == 1 and out.cause.startswith("busy / changed since plan") and w.match(d) is not None
    finally:
        other.rollback()
        other.close()


def test_a_concurrent_update_that_commits_while_the_lock_waits_is_a_serialization_failure(w, dsn, monkeypatch):
    d, k = _two_writes(w)
    monkeypatch.setattr(msc, "LOCK_TIMEOUT", "5s")
    other = psycopg2.connect(**dsn)
    with other.cursor() as oc:
        oc.execute("UPDATE matches SET venue = 'Meta APEX' WHERE id = %s", (d,))

    def commit_once_the_run_waits():  # the sweep commits while this run is blocked on the row
        watcher = psycopg2.connect(**dsn)
        watcher.autocommit = True
        try:
            deadline = time.monotonic() + 10
            with watcher.cursor() as wc:
                while time.monotonic() < deadline:
                    wc.execute(
                        "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
                        "AND wait_event_type = 'Lock'"
                    )
                    if wc.fetchone()[0]:
                        break
                    time.sleep(0.02)
        finally:
            watcher.close()
            other.commit()

    sweep = threading.Thread(target=commit_once_the_run_waits)
    sweep.start()
    try:
        out = w.run(apply=True)
    finally:
        sweep.join()
        other.close()
    assert out.code == 1 and out.cause.startswith("busy / changed since plan") and "could not serialize" in out.cause
    assert w.match(d) is not None and w.match(k["fork"])["status"] == "scheduled" and w.archives() == []


def test_the_lock_does_not_stall_an_mma_insert(w, dsn, monkeypatch):
    """The planned rows are locked by id, with no join: locking through the league would block every new bout."""
    d, k = _two_writes(w)
    real = msc.write_archive
    inserted = []

    def meanwhile(cur, archive, writes, reach):
        other = psycopg2.connect(**dsn)
        try:
            with other.cursor() as oc:
                oc.execute("SET lock_timeout = '500ms'")
                oc.execute(
                    "INSERT INTO matches (league_id, home_team_id, away_team_id, match_date, status, season) "
                    "VALUES (%s, %s, %s, now() + interval '9 days', 'scheduled', '2026')",
                    (w.league, w.f["Al"], w.f["Bo"]),  # the league's and even the deleted row's own fighters
                )
            other.commit()
            inserted.append(True)
        finally:
            other.close()
        return real(cur, archive, writes, reach)

    monkeypatch.setattr(msc, "write_archive", meanwhile)
    out = w.run(apply=True)
    assert out.code == 0 and inserted == [True]


def test_nothing_can_change_under_the_planned_rows_or_their_twins_while_the_transaction_is_open(w, dsn, monkeypatch):
    """What the two row locks are for. FOR UPDATE on a planned row: a child row another session adds needs the
    row for its foreign-key check, so it waits, and nothing can slip in between the archive and the DELETE.
    FOR SHARE on a retired row's twin: it cannot stop being the finished bout while the label is written."""
    d, k = _two_writes(w)
    real = msc.write_archive
    blocked = {}
    attempts = {
        "a prediction on the row being deleted": (
            "INSERT INTO predictions (match_id, model_name, model_version, prediction_type, predicted_outcome, "
            "confidence, probabilities) VALUES (%s, 'ensemble_mma_ml', 'late', 'moneyline', 'home', 0.6, '{}')",
            d,
        ),
        "odds on the row being retired": (
            "INSERT INTO odds (match_id, bookmaker, market_type, selection, odds_decimal) "
            "VALUES (%s, 'late', 'moneyline', 'home', 1.9)",
            k["fork"],
        ),
        "the twin stops being finished": ("UPDATE matches SET status = 'postponed' WHERE id = %s", k["twin"]),
        "the twin is deleted": ("DELETE FROM matches WHERE id = %s", k["twin"]),
    }

    def meanwhile(cur, archive, writes, reach):
        for what, (statement, row) in attempts.items():
            other = psycopg2.connect(**dsn)
            try:
                with other.cursor() as oc:
                    oc.execute("SET lock_timeout = '300ms'")
                    try:
                        oc.execute(statement, (row,))
                        blocked[what] = False
                    except pg_errors.LockNotAvailable:
                        blocked[what] = True
            finally:
                other.rollback()
                other.close()
        return real(cur, archive, writes, reach)

    monkeypatch.setattr(msc, "write_archive", meanwhile)
    out = w.run(apply=True)
    assert out.code == 0 and (out.deleted, out.retired) == (1, 1)
    assert blocked == dict.fromkeys(attempts, True)


# ── the prod-shaped scenario (2026-11-28) and the 11-07 backfill ──────

PROD_AS_OF = datetime(2026, 11, 28, 7, 40, tzinfo=timezone.utc)
SHIFT = NOW - PROD_AS_OF  # every prod timestamp below moves by this, so each row is as old as it was on prod


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc) + SHIFT


DROPPED = {"espn_status": "DROPPED_FROM_CARD", "season_type": "regular", "status_source": "espn_scoreboard"}
PROD_DROPPED = [  # id, home, away, kickoff, cancelled_espn_id, event, updated_at, predictions
    (
        "58035874-a08d-464b-a3fa-4f41027a87d5",
        "Andre Petroski",
        "Azamat Bekoev",
        "2026-10-31 21:00",
        "401928108",
        "600061420",
        "2026-11-01 09:15:58",
        4,
    ),
    (
        "b9eaafee-ffd1-4149-8987-ff2d3d7c7f60",
        "Gaston Bolaños",
        "Francis Marshall",
        "2026-10-31 21:00",
        "401928110",
        "600061420",
        "2026-11-01 09:15:58",
        4,
    ),
    (
        "da9a6ce0-67b5-42f8-af21-862e7b96c1e6",
        "Carlos Leal",
        "Randy Brown",
        "2026-11-01 00:00",
        "401928103",
        "600061420",
        "2026-11-01 09:15:58",
        4,
    ),
    (
        "39744d58-9cd7-4324-8f46-6c417e3b78a5",
        "Gabriel Lorenço",
        "Alvin Hines",
        "2026-11-07 22:00",
        "401928121",
        "600061268",
        "2026-11-08 04:15:26",
        4,
    ),
    (
        "b433c944-1f07-4c94-8124-83cc79eabf61",
        "Wes Schultz",
        "Mantas Kondratavičius",
        "2026-11-08 01:00",
        "401928112",
        "600061268",
        "2026-11-08 04:15:26",
        4,
    ),
    (
        "58c7d421-2bc4-4633-91dd-6650172a90a5",
        "Nazim Sadykhov",
        "Jefferson Nascimento",
        "2026-11-14 22:00",
        "401913648",
        "600061400",
        "2026-11-15 06:00:54",
        3,
    ),
    (
        "b9d5ce7b-984a-40a3-8669-43df0f78fe45",
        "Adrian Yañez",
        "Juan Diaz",
        "2026-11-14 22:00",
        "401922646",
        "600061400",
        "2026-11-15 06:00:54",
        3,
    ),
]
BASHI_CALDERON = "0f6e52e8-5fe8-4fdd-b5a4-7150bbdd76b5"  # FOUGHT on 2026-11-07 (ESPN 401933235); stuck cancelled
BRENNAN_BASHI = "bca3f56a-6b45-4fb5-9ed4-6d11cac6e09b"
BRADY_BONFIM = "a3c2eb51-f8f4-4e02-8149-e70fc2d6bc0e"
PROD_REDRAWN = [  # id, home, away, kickoff, external espn id, redrawn_espn_id, updated_at
    (
        BASHI_CALDERON,
        "Austin Bashi",
        "Carlos Calderon",
        "2026-11-07 22:00",
        "401933235",
        "401928114",
        "2026-11-07 22:45:01",
    ),
    (
        BRENNAN_BASHI,
        "Lucas Brennan",
        "Austin Bashi",
        "2026-11-07 22:00",
        "401928114",
        "401928114",
        "2026-11-05 02:45:01",
    ),
    (BRADY_BONFIM, "Sean Brady", "Gabriel Bonfim", "2026-11-08 01:00", None, "401911641", "2026-10-30 22:30:01"),
]
PROD_FORKS = (
    [  # fork id, home, away, fork kickoff, twin id, twin kickoff, twin score, rec status, fork prices, twin prices
        (
            "d183aa98-0892-4e05-beea-2aff33e2b42b",
            "Tabatha Ricci",
            "Fatima Kline",
            "2026-07-18 21:00",
            "a0c2b9f2-ad1d-4627-ba82-bac855411935",
            "2026-07-19 00:00",
            (0, 1),
            "lost",
            (6, 0),
            (16, 127),
        ),
        (
            "83b53c35-9a93-4e44-9211-062d53a226a8",
            "Vicente Luque",
            "Tresean Gore",
            "2026-08-15 21:00",
            "00e76830-402d-467b-a42b-93b08bca32b0",
            "2026-08-15 23:00",
            (0, 1),
            "lost",
            (6, 11),
            (14, 230),
        ),
        (
            "87616b7b-9952-4e40-9939-b57831e418be",
            "Chidi Njokuani",
            "Joel Álvarez",
            "2026-08-15 21:00",
            "3e54bd44-37d4-43f8-af86-72b07a610017",
            "2026-08-15 23:00",
            (1, 0),
            "won",
            (8, 8),
            (14, 164),
        ),
        (
            "5583b79f-f933-4aba-8e5e-0c9cdfdeeae6",
            "Vicente Luque",
            "Tresean Gore",
            "2026-08-15 21:30",
            "00e76830-402d-467b-a42b-93b08bca32b0",
            "2026-08-15 23:00",
            (0, 1),
            "lost",
            (2, 8),
            (14, 230),
        ),
        (
            "84cdc8e7-4e04-42a1-92ff-4bc3ad212d4c",
            "Neil Magny",
            "Ramiz Brahimaj",
            "2026-08-15 23:00",
            "7fe2017a-144a-4602-8014-a81148ea531a",
            "2026-08-15 21:30",
            (1, 0),
            "void",
            (14, 181),
            (0, 0),
        ),
        (
            "dabf8a64-1e72-46d6-a5d9-74d8926483a6",
            "Kennedy Nzechukwu",
            "Shamil Gaziev",
            "2026-08-23 00:00",
            "8ebfa6d4-681b-4a8f-8b0b-3b88c714984a",
            "2026-08-22 21:00",
            (0, 1),
            "void",
            (8, 12),
            (0, 0),
        ),
    ]
)
HOLLAND_SMITH = "c6294093-121f-496b-af97-b0a8b9621049"
PROD_FINISHED = [  # the bouts the dropped fighters fought instead, as prod holds them
    ("Andre Petroski", "Mantas Kondratavičius", "2026-11-07 22:00"),
    ("Dakota Hope", "Francis Marshall", "2026-10-31 21:00"),
    ("Randy Brown", "Jacobe Smith", "2026-11-01 00:00"),
    ("Thomas Petersen", "Gabriel Lorenço", "2026-11-07 22:00"),
    ("Alatengheili", "Juan Diaz", "2026-11-14 22:00"),
]


def _prod_row(w, match_id, home, away, kickoff, status, external, metadata, updated_at, scores=(None, None)):
    w.exec(
        "INSERT INTO matches (id, league_id, home_team_id, away_team_id, match_date, status, season, external_ids, "
        "metadata, home_score, away_score, updated_at) VALUES (%s, %s, %s, %s, %s, %s, '2026', %s::jsonb, %s::jsonb, "
        "%s, %s, %s)",
        match_id,
        w.league,
        w.fighter(home),
        w.fighter(away),
        at(kickoff),
        status,
        json.dumps(external),
        json.dumps(metadata),
        scores[0],
        scores[1],
        at(updated_at),
    )


def _prod(w) -> dict:
    """The 17 stale UFC rows of 2026-11-28 with the rows around them, as the read-only prod map recorded them
    (the one scenario that inserts rows by hand: it is prod's data, not the output of today's code)."""
    w.fighter("Azamat Bekoev", espn=None)  # the one MMA fighter row without an athlete id
    for match_id, home, away, kickoff, espn, event, updated, predictions in PROD_DROPPED:
        meta = {**DROPPED, "cancelled_espn_id": espn, "dropped_from_event": event}
        _prod_row(w, match_id, home, away, kickoff, "cancelled", {}, meta, updated)
        for n in range(predictions):
            w.prediction(match_id, f"v{n}")
        w.features(match_id, 2)
    for match_id, home, away, kickoff, espn, redrawn, updated in PROD_REDRAWN:
        meta = {"season_type": "regular", "redrawn_espn_id": redrawn}
        _prod_row(w, match_id, home, away, kickoff, "cancelled", {"espn": espn} if espn else {}, meta, updated)
        w.prediction(match_id)
        w.features(match_id, 2)
    w.odds(BASHI_CALDERON, 4)
    w.snapshots(BASHI_CALDERON, 4)
    for home, away, kickoff in PROD_FINISHED:
        w.finished(home, away, at(kickoff), metadata={"result_detail": "FINAL", "result_source": "espn_scoreboard"})
    twins = set()
    for fork, home, away, kickoff, twin, twin_kickoff, score, rec, prices, twin_prices in PROD_FORKS:
        if twin not in twins:
            twins.add(twin)
            meta = {"result_detail": "FINAL", "result_source": "espn_scoreboard"}
            _prod_row(w, twin, home, away, twin_kickoff, "finished", {}, meta, "2026-09-04 17:36:48", score)
            w.rec(w.prediction(twin), twin, "lost")  # the twin's own prediction (the same key) and its native rec
            w.odds(twin, twin_prices[0])
            w.snapshots(twin, twin_prices[1])
        _prod_row(w, fork, home, away, kickoff, "scheduled", {}, {}, "2026-08-16 20:45:01")
        w.prediction(fork, "v0")
        w.rec(w.prediction(fork), twin, rec)  # settled, re-pointed onto the twin on 2026-09-04
        w.odds(fork, prices[0])
        w.snapshots(fork, prices[1])
        w.features(fork, 2)
    meta = {"espn_status": "DROPPED_FROM_CARD", "status_source": "espn_scoreboard", "dropped_from_event": "600059599"}
    _prod_row(
        w,
        HOLLAND_SMITH,
        "Kevin Holland",
        "Jacobe Smith",
        "2026-07-19 00:00",
        "cancelled",
        {},
        meta,
        "2026-11-02 03:52:12",
    )
    w.rec(w.prediction(HOLLAND_SMITH), HOLLAND_SMITH, "void")
    return {
        "dropped": [r[0] for r in PROD_DROPPED],
        "forks": [r[0] for r in PROD_FORKS],
        "twin_of": {r[0]: r[4] for r in PROD_FORKS},
        "redrawn": [r[0] for r in PROD_REDRAWN],
    }


def _backfill_1107(w):
    """What `backfill_results.py --sport mma --dates 2026-11-07` leaves once fetch_upcoming's re-draw fix is live
    (the other workstream; simulated here, replayed for real in the merged tree): the fought bout is re-opened and
    finished with its result, and the two re-drawn rows the finished card does not list carry the drop proof,
    their re-draw marker kept."""
    w.exec(
        "UPDATE matches SET status = 'finished', home_score = 1, away_score = 0, "
        'metadata = (metadata - \'redrawn_espn_id\') || \'{"reopened_redrawn_espn_id": "401928114", '
        '"result_detail": "FINAL", "result_source": "espn_scoreboard"}\' WHERE id = %s',
        BASHI_CALDERON,
    )
    stamp = {"espn_status": "DROPPED_FROM_CARD", "status_source": "espn_scoreboard", "dropped_from_event": "600061268"}
    w.exec(
        "UPDATE matches SET metadata = metadata || %s::jsonb, external_ids = external_ids - 'espn' WHERE id = %s",
        json.dumps({**stamp, "cancelled_espn_id": "401928114"}),
        BRENNAN_BASHI,
    )
    w.exec("UPDATE matches SET metadata = metadata || %s::jsonb WHERE id = %s", json.dumps(stamp), BRADY_BONFIM)


def _next_dump(w):
    time.sleep(1.1)  # dump stamps are whole seconds: this one is after everything written so far
    w.dump(age_hours=0)


SEVEN_KEPT = plan(keep=7)  # 1 rec_home + 6 retired duplicates: the steady state, exit 0


def test_the_prod_rows_of_2026_11_28_plan_as_the_design_says(w, caplog):
    ids = _prod(w)
    before = w.fingerprint()
    with caplog.at_level(logging.INFO, logger=LOG):
        out = w.run()
    assert out.code == 3 and w.fingerprint() == before
    assert "PLAN delete=7 retire=6 keep=1 acked=0 wait=0 anomaly=3" in caplog.text
    assert {p.facts.id for p in out.plan} == set(ids["dropped"]) | set(ids["forks"]) | set(ids["redrawn"]) | {
        HOLLAND_SMITH
    }
    for row in ids["dropped"]:
        assert decision(out, row) == ("DELETE", "dropped_from_card")
    for row in ids["redrawn"]:  # the fought bout among them: never a delete
        assert decision(out, row) == ("ANOMALY", "redrawn_unproven")
    for p in out.plan:
        if p.facts.id in ids["forks"]:
            assert p.decision == msc.Decision("RETIRE", "pinned_duplicate", ids["twin_of"][p.facts.id])
    assert decision(out, HOLLAND_SMITH) == ("KEEP", "rec_home")
    lone = [r.getMessage() for r in caplog.records if "prices_only_on_duplicate" in r.getMessage()]
    assert (
        len(lone) == 2 and "odds=14 snapshots=181" in lone[0] + lone[1] and "odds=8 snapshots=12" in lone[0] + lone[1]
    )
    page = msc.page_text(out.code, False, out.cause, out.plan, out.as_of, 96).splitlines()
    assert page[1] == "PLAN delete=7 retire=6 keep=1 acked=0 wait=0 anomaly=3" and len(page) == 5
    assert page[2].startswith("- a3c2eb51 Sean Brady v Gabriel Bonfim ") and "redrawn_unproven, held 16 days" in page[2]


def test_prod_apply_first_then_the_backfill(w):
    ids = _prod(w)
    recs_before = w.q("SELECT * FROM betting_recommendations ORDER BY id")
    out = w.run(apply=True)
    assert out.code == 3 and (out.deleted, out.retired) == (7, 6)
    lines = read_archive(out.archive)
    assert len(lines) == 13 + 26 + 14  # the 13 written rows; the deleted rows' 26 predictions and 14 feature rows
    assert all(w.match(row) is None for row in ids["dropped"])
    for fork in ids["forks"]:
        row = w.match(fork)
        assert row["status"] == "cancelled" and row["metadata"]["orphan_of"] == ids["twin_of"][fork]
    assert w.q("SELECT * FROM betting_recommendations ORDER BY id") == recs_before  # no rec moved or changed
    assert w.children("84cdc8e7-4e04-42a1-92ff-4bc3ad212d4c") == {
        "predictions": 2,
        "odds": 14,
        "odds_snapshots": 181,
        "features_cache": 2,
    }
    assert w.children(BASHI_CALDERON) == {"predictions": 1, "odds": 4, "odds_snapshots": 4, "features_cache": 2}
    again = w.run(apply=True)
    assert again.code == 3 and counts(again) == plan(keep=7, anomaly=3)  # every day, until the backfill

    _backfill_1107(w)
    out = w.run(apply=True)  # the same morning: the two stamped rows wait for a dump that holds them
    assert out.code == 0 and counts(out) == plan(keep=7, wait=2) and out.deleted == 0
    _next_dump(w)
    out = w.run(apply=True)
    assert out.code == 0 and out.deleted == 2 and counts(out) == plan(delete=2, keep=7)
    assert w.match(BRENNAN_BASHI) is None and w.match(BRADY_BONFIM) is None
    fought = w.match(BASHI_CALDERON)
    assert fought["status"] == "finished" and w.children(BASHI_CALDERON)["odds"] == 4  # out of scope, intact
    final = w.run(apply=True)
    assert final.code == 0 and counts(final) == SEVEN_KEPT and (final.deleted, final.retired) == (0, 0)


def test_prod_the_backfill_first_then_apply(w):
    ids = _prod(w)
    _backfill_1107(w)
    _next_dump(w)
    out = w.run()
    assert out.code == 0 and counts(out) == plan(delete=9, retire=6, keep=1)  # within every default cap
    out = w.run(apply=True)
    assert out.code == 0 and (out.deleted, out.retired) == (9, 6)
    assert all(w.match(row) is None for row in ids["dropped"] + [BRENNAN_BASHI, BRADY_BONFIM])
    assert w.match(BASHI_CALDERON)["status"] == "finished" and w.match(HOLLAND_SMITH)["status"] == "cancelled"
    final = w.run(apply=True)
    assert final.code == 0 and counts(final) == SEVEN_KEPT
    assert {decision(final, f) for f in ids["forks"]} == {("KEEP", "retired_duplicate")}
    assert decision(final, HOLLAND_SMITH) == ("KEEP", "rec_home")


# ── the command line, end to end ──────────────────────────────────────


def test_main_runs_the_dry_run_then_the_apply_and_pages_only_on_a_non_zero_exit(w, dsn, monkeypatch, tmp_path):
    (d,) = w.drop(("Al", "Bo"))
    lost = w.row("Ed", "Fy", CARD)
    sent = []
    monkeypatch.setattr(msc.telegram_notify, "send_plain_text", lambda text: sent.append(text) or "sent")
    acks = tmp_path / "acks.csv"
    acks.write_text("match_id,reason,evidence\n", encoding="utf-8")
    url = f"postgresql://{dsn['user']}@/{dsn['dbname']}?host={dsn['host']}"
    argv = ["--database-url", url, "--backup-dir", str(w.backups), "--ack-list", str(acks)]

    assert msc.main(argv) == 3 and w.match(d) is not None  # the DAG's report-only command: nothing written
    assert len(sent) == 1 and "scheduled_no_result, held 6 days: backfill that card" in sent[0]
    # the page names the days to backfill, both sides of the UTC midnight the card may straddle: no placeholder
    days = f"{CARD - timedelta(days=1):%Y-%m-%d},{CARD:%Y-%m-%d}"
    assert f"backfill_results.py --sport mma --dates {days} (dry run, then --apply --expect-plan)" in sent[0]
    assert "<date" not in sent[0] and "<twin>" not in sent[0]
    assert sent[0].startswith(
        "mma_stale_bout_cleanup exit 3 (dry run): anomalies held\n"
        "PLAN delete=1 retire=0 keep=0 acked=0 wait=0 anomaly=1\n"
        f"- {lost[:8]} Ed v Fy "
    )
    assert msc.main(argv + ["--apply"]) == 3 and w.match(d) is None  # the safe write is in, the anomaly still pages
    assert len(sent) == 2 and sent[1].startswith(
        "mma_stale_bout_cleanup exit 3 (apply): anomalies held\nPLAN delete=1 "
    )

    acks.write_text(f"match_id,reason,evidence\n{lost},scheduled_no_result,never on ESPN's card; reviewed\n")
    assert msc.main(argv + ["--apply"]) == 0 and len(sent) == 2  # acknowledged: exit 0 and no page
    assert msc.main(argv + ["--apply", "--max-deletes", "-1"]) == 2 and len(sent) == 3 and "unusable request" in sent[2]
