"""The SQL a sweep runs for a sport that is NOT a fight-card sport, pinned
statement by statement against a real Postgres (a throwaway cluster built from
services/data-ingestion/db/migrations, one database per test from a template).

The re-draw fix in fetch_upcoming.py (a re-drawn slot ESPN lists again is
re-opened, a finished card proves an unlisted one never fought, a result
refused on a cancelled row is counted) is for fight-card sports only
(SportConfig.card_events: MMA). Tennis, a 1v1 sport whose slots are re-drawn
the same way, and the team sports must run exactly the statements they ran
before it. Each replay below drives the real handlers (process_event,
record_results) through the listings the fix is about and the ordinary ones
around them — for tennis: a slot re-drawn under one competition id, the
original pairing listed again, the new pairing under a second id, both finals
(refused: a released slot stays final), a moved kickoff, a reversed listing, a
cancelled and a postponed competition; for soccer and NHL: new teams, a moved
kickoff, results, a row an operator cancelled that ESPN reports final
(refused), a postponement, a drifted team pair (ForkRefused) — and records the
text of every statement the cursor executes, in order.

The recording in tests/unit/fixtures/fetch_upcoming_non_card_sql.json was taken
on the commit before the fix (5ecd739): this file and the fixture were committed
first, the fix after (only the checks that name the fix's own statements were
added with it; the replays and the fixture are as first committed). A statement
added, dropped, reordered or reworded for one of these sports fails here and
the message shows the first difference.

Re-record ONLY when a statement these sports run is changed on purpose (then
say so in the commit):
    AUSPEX_RECORD_SQL=1 TZ=UTC pytest tests/unit/test_fetch_upcoming_non_card_sql_pg.py -q --rootdir=.

Skipped where no Postgres server binaries are on PATH (initdb, pg_ctl).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

psycopg2 = pytest.importorskip("psycopg2")
from psycopg2.extras import RealDictCursor  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO / "scripts"
MIGRATIONS = REPO / "services" / "data-ingestion" / "db" / "migrations"
GOLDEN = Path(__file__).resolve().parent / "fixtures" / "fetch_upcoming_non_card_sql.json"
RECORD = os.environ.get("AUSPEX_RECORD_SQL") == "1"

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


fu = _load("fetch_upcoming_non_card_sql", "fetch_upcoming.py")

NOW = datetime.now(timezone.utc).replace(second=0, microsecond=0)  # ESPN's dates carry minutes, not seconds
T = NOW - timedelta(days=1)


@pytest.fixture(scope="module")
def cluster(tmp_path_factory):
    base = tmp_path_factory.mktemp("pg")
    data = base / "data"
    sock = Path(tempfile.mkdtemp(prefix="pgq", dir="/tmp"))  # a Unix socket path is limited to ~100 bytes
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
def recorded(dsn):
    """(cursor, the text of every statement it executed so far)."""
    statements: list[str] = []

    class Recording(RealDictCursor):
        def execute(self, query, vars=None):
            statements.append(query if isinstance(query, str) else query.decode())
            return super().execute(query, vars)

    conn = psycopg2.connect(**dsn)
    with conn.cursor(cursor_factory=Recording) as c:
        yield c, statements
    conn.rollback()
    conn.close()


@pytest.fixture(autouse=True)
def identity_stats(monkeypatch):
    for key in list(fu.IDENTITY_STATS):
        monkeypatch.setitem(fu.IDENTITY_STATS, key, 0)
    return fu.IDENTITY_STATS


# ── ESPN payloads ─────────────────────────────────────────────────────


def _when(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%MZ")


def _status(state: str, name: str, detail: str = "Final") -> dict:
    return {"type": {"state": state, "completed": name.startswith("STATUS_F"), "name": name, "detail": detail}}


def _tennis(comp_id, when, first, second, state="pre", name="STATUS_SCHEDULED", winner=None):
    """A tennis competition: two athletes by array position, no ESPN id read for them."""
    sides = [{"athlete": {"displayName": n}, "winner": winner == i} for i, n in enumerate((first, second))]
    return {"id": comp_id, "date": _when(when), "status": _status(state, name), "competitors": sides}


def _final(comp_id, when, first, second, winner=0):
    return _tennis(comp_id, when, first, second, state="post", name="STATUS_FINAL", winner=winner)


def _tournament(event_id, *comps):
    """A tennis event is a tournament: its matches sit two levels down."""
    return {"id": event_id, "season": {"type": 2}, "groupings": [{"competitions": list(comps)}]}


def _team(comp_id, when, home, away, state="pre", name="STATUS_SCHEDULED", score=None, detail="Final", plays=()):
    """A team-sport competition; a side is (display name, ESPN team id)."""

    def side(which, team, goals):
        return {
            "homeAway": which,
            "id": team[1],
            "team": {"id": team[1], "displayName": team[0], "name": team[0], "location": team[0]},
            "score": None if goals is None else str(goals),
        }

    home_goals, away_goals = score if score is not None else (None, None)
    return {
        "id": comp_id,
        "date": _when(when),
        "venue": {"fullName": "Test Park"},
        "status": _status(state, name, detail),
        "competitors": [side("home", home, home_goals), side("away", away, away_goals)],
        "details": [
            {"scoringPlay": True, "shootout": False, "team": {"id": tid}, "clock": {"displayValue": clock}}
            for tid, clock in plays
        ],
    }


def _game(event_id, comp, season_type=2):
    """A team-sport event is one match."""
    return {"id": event_id, "season": {"type": season_type}, "competitions": [comp]}


def _fixtures(cur, cfg, league_id, slug, *events):
    """One fixtures sweep over a buffered list of events, as fetch_all runs it."""
    pair_index = fu.build_pair_index(cfg, list(events))
    return sum(fu.process_event(cur, cfg, league_id, ev, pair_index=pair_index, league_slug=slug) for ev in events)


def _setup(cur, sql: str) -> None:
    """A statement of the test's own (not the sweep's): on a second cursor of the same transaction, unrecorded."""
    with cur.connection.cursor() as plain:
        plain.execute(sql)


def _rows(cur, sport):
    """The sport's rows afterwards, read on an unrecorded cursor."""
    with cur.connection.cursor(cursor_factory=RealDictCursor) as plain:
        plain.execute(_ROWS_SQL, (sport,))
        return [dict(r) for r in plain.fetchall()]


_ROWS_SQL = """
    SELECT th.name AS home, ta.name AS away, m.status, m.home_score, m.away_score,
           m.external_ids->>'espn' AS espn, m.metadata->>'redrawn_espn_id' AS redrawn,
           m.match_date
      FROM matches m
      JOIN leagues l ON l.id = m.league_id
      JOIN teams th ON th.id = m.home_team_id
      JOIN teams ta ON ta.id = m.away_team_id
     WHERE l.sport = %s
     ORDER BY th.name, ta.name, m.match_date
"""


# ── the replays ───────────────────────────────────────────────────────


def replay_tennis(cur):
    """A slot re-drawn and drawn back (ESPN 185138 on prod), then both pairings final; ordinary matches around it."""
    cfg = fu.SPORT_CONFIGS["tennis"]
    league = fu.ensure_league(cur, cfg, *cfg.leagues["atp"])
    later = T + timedelta(hours=2)
    # 1. X lists P (Fritz v Tsitsipas); an ordinary match beside it.
    _fixtures(
        cur,
        cfg,
        league,
        "atp",
        _tournament("e1", _tennis("X", T, "Fritz", "Tsitsipas"), _tennis("Z", T, "Alcaraz", "Sinner")),
    )
    # 2. X lists Q (Fritz v Hijikata): the slot was re-drawn; P is released.
    _fixtures(cur, cfg, league, "atp", _tournament("e1", _tennis("X", T, "Fritz", "Hijikata")))
    # 3. X lists P again: Q is released, and P stays the cancelled row it was released as.
    _fixtures(cur, cfg, league, "atp", _tournament("e1", _tennis("X", T, "Fritz", "Tsitsipas")))
    # 4. Q is listed under a new id Y beside P; Z's kickoff moved and its players are listed the other way round;
    #    W is new, then cancelled; V is new, then postponed.
    _fixtures(
        cur,
        cfg,
        league,
        "atp",
        _tournament(
            "e1",
            _tennis("X", T, "Fritz", "Tsitsipas"),
            _tennis("Y", T, "Fritz", "Hijikata"),
            _tennis("Z", later, "Sinner", "Alcaraz"),
            _tennis("W", T, "Rune", "Ruud"),
            _tennis("V", T, "Paul", "Shelton"),
        ),
    )
    _fixtures(
        cur,
        cfg,
        league,
        "atp",
        _tournament(
            "e1",
            _tennis("W", T, "Rune", "Ruud", state="post", name="STATUS_CANCELED"),
            _tennis("V", T, "Paul", "Shelton", state="post", name="STATUS_POSTPONED"),
        ),
    )
    # 5. The results sweep, twice: both pairings of the re-drawn slot final (each on a released row: refused), Z
    #    final, a match never seen as a fixture final, W still cancelled.
    finals = _tournament(
        "e1",
        _final("X", T, "Fritz", "Tsitsipas"),
        _final("Y", T, "Fritz", "Hijikata", winner=1),
        _final("Z", later, "Sinner", "Alcaraz"),
        _final("U", T, "Medvedev", "Zverev", winner=1),
        _tennis("W", T, "Rune", "Ruud", state="post", name="STATUS_CANCELED"),
    )
    written = [fu.record_results(cur, cfg, league, [finals], "atp") for _ in range(2)]
    assert written == [2, 2]
    rows = {(r["home"], r["away"]): r for r in _rows(cur, "tennis")}
    # A released slot stays final in tennis, whoever ESPN lists on it afterwards: both rows of the re-drawn slot
    # are cancelled, carry the marker, and took no result.
    for pair, espn in ((("Fritz", "Tsitsipas"), "X"), (("Fritz", "Hijikata"), "Y")):
        assert (rows[pair]["status"], rows[pair]["redrawn"], rows[pair]["espn"]) == ("cancelled", "X", espn)
        assert (rows[pair]["home_score"], rows[pair]["away_score"]) == (None, None)
    assert (rows[("Alcaraz", "Sinner")]["status"], rows[("Alcaraz", "Sinner")]["match_date"]) == ("finished", later)
    assert (rows[("Alcaraz", "Sinner")]["home_score"], rows[("Alcaraz", "Sinner")]["away_score"]) == (0, 1)
    assert rows[("Medvedev", "Zverev")]["status"] == "finished"
    assert rows[("Rune", "Ruud")]["status"] == "cancelled" and rows[("Paul", "Shelton")]["status"] == "postponed"
    assert len(rows) == 6
    assert {k: v for k, v in fu.IDENTITY_STATS.items() if v} == {}  # tennis: a refused result is a WARNING, not a count


# Invented clubs and ESPN team ids: no row of scripts/data/soccer_team_espn_seed.csv and no real alias names them,
# so the replay's lookups do not move when the seed grows.
ABBOTS, BRACKEN = ("Abbots Vale", "910001"), ("Bracken Moor", "910002")
CINDER, DUNMORE = ("Cinderford", "910003"), ("Dunmore", "910004")
ELMSTEAD, FENWICK = ("Elmstead", "910005"), ("Fenwick Green", "910006")
QUARRY = ("Quarry Hill", "910099")


def replay_soccer(cur):
    """New clubs, a moved kickoff, results (one with scoring plays), an operator's cancel ESPN reports final, a
    postponement, and a competition whose team pair drifted (refused as a fork)."""
    cfg = fu.SPORT_CONFIGS["soccer"]
    league = fu.ensure_league(cur, cfg, *cfg.leagues["eng.1"])
    later = T + timedelta(hours=3)
    _fixtures(
        cur,
        cfg,
        league,
        "eng.1",
        _game("e1", _team("1", T, ABBOTS, BRACKEN)),
        _game("e2", _team("2", T, CINDER, DUNMORE)),
        _game("e3", _team("3", T, ELMSTEAD, FENWICK)),
    )
    # The kickoff of 1 moved; 2 was cancelled by an operator (no status_source); 3 is postponed.
    _setup(cur, "UPDATE matches SET status = 'cancelled' WHERE external_ids->>'espn' = '2'")
    _fixtures(
        cur,
        cfg,
        league,
        "eng.1",
        _game("e1", _team("1", later, ABBOTS, BRACKEN)),
        _game("e2", _team("2", T, CINDER, DUNMORE)),
        _game("e3", _team("3", T, ELMSTEAD, FENWICK, state="post", name="STATUS_POSTPONED")),
    )
    # Competition 1 now parses with another home side (a new ESPN team id under a new name: a new row), the away
    # side unchanged: the pair drifted under a fixed fixture, refused as a fork.
    _fixtures(cur, cfg, league, "eng.1", _game("e1", _team("1", later, QUARRY, BRACKEN)))
    full_time = {"state": "post", "name": "STATUS_FULL_TIME", "detail": "FT"}
    plays = ((ABBOTS[1], "17'"), (BRACKEN[1], "50'"), (ABBOTS[1], "80'"))
    finals = [
        _game("e1", _team("1", later, ABBOTS, BRACKEN, score=(2, 1), plays=plays, **full_time)),
        _game("e2", _team("2", T, CINDER, DUNMORE, score=(0, 0), **full_time)),
        _game("e4", _team("4", T, DUNMORE, ELMSTEAD, score=(1, 3), **full_time)),
    ]
    written = [fu.record_results(cur, cfg, league, finals, "eng.1") for _ in range(2)]
    assert written == [2, 2]
    rows = {(r["home"], r["away"]): r for r in _rows(cur, "soccer")}
    moved = rows[("Abbots Vale", "Bracken Moor")]
    assert (moved["status"], moved["match_date"], moved["home_score"], moved["away_score"]) == ("finished", later, 2, 1)
    # The operator's cancel stands although ESPN reports a full-time score for it.
    operators = rows[("Cinderford", "Dunmore")]
    assert (operators["status"], operators["home_score"], operators["away_score"]) == ("cancelled", None, None)
    assert rows[("Elmstead", "Fenwick Green")]["status"] == "postponed"
    assert rows[("Dunmore", "Elmstead")]["status"] == "finished"
    assert len(rows) == 4
    # Soccer's refused result is a WARNING, never a count; the drifted pair is the one refusal counted.
    assert {k: v for k, v in fu.IDENTITY_STATS.items() if v} == {"forks_refused": 1}


ICE_A, ICE_B = ("Harbor City Gulls", "920001"), ("Iron Range Miners", "920002")
ICE_C, ICE_D = ("Juniper Bay Otters", "920003"), ("Kettle Falls Elk", "920004")


def replay_nhl(cur):
    """A team sport without club-name tiers: a preseason game, a moved kickoff, a final decided in overtime, an
    operator's cancel ESPN reports final, a cancellation."""
    cfg = fu.SPORT_CONFIGS["nhl"]
    league = fu.ensure_league(cur, cfg, *cfg.leagues["nhl"])
    later = T + timedelta(hours=1)
    _fixtures(
        cur,
        cfg,
        league,
        "nhl",
        _game("e1", _team("1", T, ICE_A, ICE_B), season_type=1),
        _game("e2", _team("2", T, ICE_C, ICE_D)),
        _game("e3", _team("3", T, ICE_B, ICE_D)),
    )
    _setup(cur, "UPDATE matches SET status = 'cancelled' WHERE external_ids->>'espn' = '2'")
    _fixtures(
        cur,
        cfg,
        league,
        "nhl",
        _game("e1", _team("1", later, ICE_A, ICE_B), season_type=1),
        _game("e3", _team("3", T, ICE_B, ICE_D, state="post", name="STATUS_CANCELED")),
    )
    final = {"state": "post", "name": "STATUS_FINAL"}
    finals = [
        _game("e1", _team("1", later, ICE_A, ICE_B, score=(4, 3), detail="Final/OT", **final), season_type=1),
        _game("e2", _team("2", T, ICE_C, ICE_D, score=(2, 5), **final)),
    ]
    written = [fu.record_results(cur, cfg, league, finals, "nhl") for _ in range(2)]
    assert written == [1, 1]
    rows = {(r["home"], r["away"]): r for r in _rows(cur, "nhl")}
    overtime = rows[("Harbor City Gulls", "Iron Range Miners")]
    assert (overtime["status"], overtime["match_date"], overtime["home_score"]) == ("finished", later, 4)
    assert rows[("Juniper Bay Otters", "Kettle Falls Elk")]["status"] == "cancelled"  # the operator's cancel stands
    assert rows[("Iron Range Miners", "Kettle Falls Elk")]["status"] == "cancelled"  # ESPN's own
    assert len(rows) == 3
    assert {k: v for k, v in fu.IDENTITY_STATS.items() if v} == {}


REPLAYS = {"tennis": replay_tennis, "soccer": replay_soccer, "nhl": replay_nhl}


# ── the pin ───────────────────────────────────────────────────────────


def _golden() -> dict:
    return json.loads(GOLDEN.read_text(encoding="utf-8")) if GOLDEN.exists() else {"statements": []}


def _record(sport: str, statements: list[str]) -> None:
    golden = _golden()
    texts: list[str] = golden["statements"]
    for s in statements:
        if s not in texts:
            texts.append(s)
    golden[sport] = [texts.index(s) for s in statements]
    used = sorted({i for key, seq in golden.items() if key != "statements" for i in seq})
    remap = {old: new for new, old in enumerate(used)}
    out = {"statements": [texts[i] for i in used]}
    out.update({key: [remap[i] for i in seq] for key, seq in sorted(golden.items()) if key != "statements"})
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _first_difference(got: list[str], want: list[str]) -> str:
    for i, (g, w) in enumerate(zip(got, want)):
        if g != w:
            return f"statement {i + 1} differs.\n--- recorded before the fix:\n{w}\n--- executed now:\n{g}"
    longer, what = (got, "executed now but not recorded") if len(got) > len(want) else (want, "recorded but not run")
    return (
        f"{len(got)} statement(s) executed, {len(want)} recorded; first one {what}:\n{longer[min(len(got), len(want))]}"
    )


@pytest.mark.parametrize("sport", sorted(REPLAYS))
def test_a_non_card_sport_executes_the_statements_recorded_before_the_redraw_fix(recorded, sport):
    cur, statements = recorded
    assert fu.SPORT_CONFIGS[sport].card_events is False
    REPLAYS[sport](cur)
    if RECORD:
        _record(sport, statements)
        pytest.skip(f"recorded {len(statements)} {sport} statement(s) to {GOLDEN}")
    golden = _golden()
    assert sport in golden, f"no recording for {sport} in {GOLDEN} (see the module docstring)"
    want = [golden["statements"][i] for i in golden[sport]]
    assert statements == want, _first_difference(statements, want)
    assert _fix_statements_in(statements) == []


# The statements the fix added. Named here, not in the replays: the recording predates them.
FIX_STATEMENTS = ("REDRAW_ROW_SQL", "REOPEN_REDRAW_SQL", "UNPROVEN_REDRAWS_SQL", "STAMP_REDRAW_SQL")


def _fix_statements_in(statements: list[str]) -> list[str]:
    return [name for name in FIX_STATEMENTS if getattr(fu, name) in statements]


def test_the_recorder_sees_the_fix_when_a_fight_card_runs_the_tennis_listings(recorded):
    """The control for "no non-card sport runs a statement of the fix": the tennis replay's re-draw (X lists P, then
    Q, then P again) and a finished card, under the MMA config and through the same recording cursor, execute all
    four — and leave the rows the other way round from tennis: the pairing ESPN listed again was fought and is
    'finished', the one it dropped carries the dropped-from-card proof."""
    cur, statements = recorded
    cfg = fu.SPORT_CONFIGS["mma"]
    assert cfg.card_events is True
    league = fu.ensure_league(cur, cfg, *cfg.leagues["ufc"])

    def card(*comps):
        return {"id": "e1", "season": {"type": 2}, "competitions": list(comps)}

    for second in ("Tsitsipas", "Hijikata", "Tsitsipas"):
        _fixtures(cur, cfg, league, "ufc", card(_tennis("X", T, "Fritz", second)))
    assert fu.record_results(cur, cfg, league, [card(_final("X", T, "Fritz", "Tsitsipas"))], "ufc") == 1
    assert _fix_statements_in(statements) == list(FIX_STATEMENTS)
    rows = {(r["home"], r["away"]): r for r in _rows(cur, "mma")}
    assert (rows[("Fritz", "Tsitsipas")]["status"], rows[("Fritz", "Tsitsipas")]["home_score"]) == ("finished", 1)
    dropped = rows[("Fritz", "Hijikata")]
    assert (dropped["status"], dropped["redrawn"], dropped["espn"]) == ("cancelled", "X", None)
    assert len(rows) == 2 and {k: v for k, v in fu.IDENTITY_STATS.items() if v} == {}


def test_the_recording_is_wide_enough_to_mean_something():
    """The recording holds each sport, and in it the statements the fix sits next to: both upserts, the status
    update, the realignment, and for tennis the release of a re-drawn slot and the reversed-listing read."""
    golden = _golden()
    assert sorted(k for k in golden if k != "statements") == sorted(REPLAYS)
    texts = golden["statements"]
    assert len(texts) == len(set(texts))

    def ran(sport: str, statement: str) -> bool:
        return any(texts[i] == statement for i in golden[sport])

    for sport in REPLAYS:
        assert ran(sport, fu.INSERT_SCHEDULED_MATCH_SQL) and ran(sport, fu.INSERT_FINISHED_MATCH_SQL)
        assert ran(sport, fu.STATUS_UPDATE_SQL)
        assert any("SET match_date = %s" in texts[i] for i in golden[sport])  # _realign_match_date moved a row
    # _release_redrawn_slot's UPDATE (the only statement that drops the ESPN id unconditionally): tennis only.
    release = [t for t in texts if "COALESCE(external_ids, '{}'::jsonb) - 'espn'" in t]
    assert len(release) == 1 and ran("tennis", release[0])
    assert not ran("soccer", release[0]) and not ran("nhl", release[0])
    assert ran("tennis", fu.REVERSED_ROW_SQL)
    # No fight-card statement: cancel_dropped_bouts returns before its first read for these sports.
    assert not any(ran(sport, fu.DROPPED_CANDIDATES_SQL) for sport in REPLAYS)
    assert _fix_statements_in(texts) == []
