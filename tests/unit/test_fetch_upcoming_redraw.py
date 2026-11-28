"""fetch_upcoming's re-draw fix without a database: what a re-draw release
is, where the re-open sits, which sports it is for, and what a refused result
counts.

A re-drawn MMA slot ESPN lists again is re-opened inside _reconcile_match_row,
after the resolved row was put at the parse's slot and only then; a finished
card stamps the releases it does not list; a result refused on a cancelled row
is counted. All three are for fight-card sports (SportConfig.card_events: MMA)
— for every other sport the new code issues no statement at all, and tennis
keeps a re-drawn slot final. The statements themselves run against a real
Postgres in test_fetch_upcoming_redraw_pg.py; the SQL the other sports execute
is pinned in test_fetch_upcoming_non_card_sql_pg.py.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from datetime import timedelta
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("_identity_fakes", HERE / "test_fetch_upcoming_identity.py")
_ident = importlib.util.module_from_spec(_spec)
sys.modules["_identity_fakes"] = _ident
_spec.loader.exec_module(_ident)

fu = _ident.fu
KICKOFF, HOME, AWAY = _ident.KICKOFF, _ident.HOME, _ident.AWAY
_row = _ident._row

MMA = fu.SPORT_CONFIGS["mma"]
TENNIS = fu.SPORT_CONFIGS["tennis"]
NOT_CARD_SPORTS = sorted(name for name, cfg in fu.SPORT_CONFIGS.items() if not cfg.card_events)
REDRAWN = {"season_type": "regular", "redrawn_espn_id": "401928114"}


def _flat(sql: str) -> str:
    return " ".join(sql.split())


class Cursor(_ident.FakeCursor):
    """The identity tests' fake `matches` table, plus the two statements of the re-open: the locking row read and
    the guarded UPDATE, which honours the release predicate as the real one does."""

    def execute(self, sql, params=None):
        flat, params = _flat(sql), tuple(params or ())
        if flat == _flat(fu.REDRAW_ROW_SQL):
            self.statements.append((flat, params))
            self._result = [
                {"status": r["status"], "metadata": r.get("metadata")} for r in self.rows if r["id"] == params[0]
            ]
        elif flat == _flat(fu.REOPEN_REDRAW_SQL):
            self.statements.append((flat, params))
            self.updates.append((flat, params))
            hit = [r for r in self.rows if r["id"] == params[0] and fu.redraw_release(r["status"], r.get("metadata"))]
            for r in hit:
                meta = dict(r["metadata"])
                r["status"] = "scheduled"
                r["metadata"] = {
                    **{k: v for k, v in meta.items() if k not in fu.REOPEN_CLEARS},
                    fu.REOPENED_KEY: meta["redrawn_espn_id"],
                }
            self._result = [{"id": r["id"]} for r in hit]
        else:
            super().execute(sql, params)

    def ran(self, statement: str) -> int:
        return sum(1 for sql, _ in self.statements if sql == _flat(statement))


class NoStatement:
    """A cursor a function must not touch."""

    def execute(self, *args, **kwargs):
        raise AssertionError(f"a statement was issued: {args[0]!r}")

    fetchone = fetchall = execute


def _bout(state="post"):
    """An individual-sport competition the identity tests' _RecordingPath resolves to HOME / AWAY."""
    comp = _ident._comp(state=state)
    for side, won in zip(comp["competitors"], (True, False)):
        side["athlete"] = side.pop("team")
        side["winner"] = won
    return comp


@pytest.fixture(autouse=True)
def identity_stats(monkeypatch):
    for key in list(fu.IDENTITY_STATS):
        monkeypatch.setitem(fu.IDENTITY_STATS, key, 0)
    return fu.IDENTITY_STATS


# ── what a re-draw release is ─────────────────────────────────────────


class TestRedrawRelease:
    @pytest.mark.parametrize(
        "metadata",
        [
            {"redrawn_espn_id": "9"},
            {"redrawn_espn_id": "9", "season_type": "regular"},
            {"redrawn_espn_id": "9", "status_source": "espn_scoreboard", "espn_status": "STATUS_CANCELED"},
            {"redrawn_espn_id": "9", "status_source": "espn_scoreboard", "espn_status": fu.DROPPED_FROM_CARD},
            {"redrawn_espn_id": "9", "status_source": None},
        ],
    )
    def test_a_cancelled_row_released_by_a_redraw_and_claimed_by_nobody_else(self, metadata):
        assert fu.redraw_release("cancelled", metadata) is True

    @pytest.mark.parametrize(
        "status, metadata",
        [
            ("cancelled", None),
            ("cancelled", {}),
            (
                "cancelled",
                {"status_source": "espn_scoreboard", "espn_status": fu.DROPPED_FROM_CARD},
            ),  # dropped, not re-drawn
            ("cancelled", {"redrawn_espn_id": "9", "orphan_of": "twin"}),  # a duplicate retired by label
            ("cancelled", {"redrawn_espn_id": "9", "status_source": "operator"}),  # someone else's cancel since
            ("cancelled", {fu.REOPENED_KEY: "9"}),  # re-opened once, then cancelled by someone: not a release
            ("scheduled", {"redrawn_espn_id": "9"}),
            ("finished", {"redrawn_espn_id": "9"}),
            ("postponed", {"redrawn_espn_id": "9"}),
            (None, {"redrawn_espn_id": "9"}),
        ],
    )
    def test_everything_else_is_not(self, status, metadata):
        assert fu.redraw_release(status, metadata) is False

    def test_a_release_is_final_for_both_upserts_with_or_without_the_drop_stamp(self):
        # The upserts' rule (espn_cancelled / ESPN_CANCELLED_SQL) is unchanged: the marker alone keeps a row final.
        stamp = {"status_source": "espn_scoreboard", "espn_status": fu.DROPPED_FROM_CARD}
        assert fu.espn_cancelled("cancelled", {"redrawn_espn_id": "9", **stamp}) is False
        assert fu.espn_cancelled("cancelled", stamp) is True  # the same stamp on a dropped 'scheduled' row

    def test_the_reopened_marker_is_not_read_as_a_cancel_or_a_release(self):
        assert fu.REOPENED_KEY not in fu.REOPEN_CLEARS
        assert fu.REOPENED_KEY not in fu.ESPN_CANCELLED_SQL and fu.REOPENED_KEY not in fu.REDRAW_RELEASE_SQL
        assert set(fu.REOPEN_CLEARS) == {
            "redrawn_espn_id",
            "espn_status",
            "status_source",
            "dropped_from_event",
            "cancelled_espn_id",
        }

    def test_every_new_statement_carries_the_release_predicate(self):
        for statement, table in (
            (fu.REOPEN_REDRAW_SQL, "matches"),
            (fu.STAMP_REDRAW_SQL, "matches"),
            (fu.UNPROVEN_REDRAWS_SQL, "m"),
        ):
            assert fu.REDRAW_RELEASE_SQL.format(t=table) in statement
        for statement in (fu.STAMP_REDRAW_SQL, fu.UNPROVEN_REDRAWS_SQL):
            assert f"->>'espn_status' IS DISTINCT FROM '{fu.DROPPED_FROM_CARD}'" in statement
        # The candidate read keeps the dropped-row read's league, window and kickoff-past predicates.
        for predicate in ("m.league_id = %s", "m.match_date BETWEEN %s AND %s", "m.match_date < NOW()"):
            assert predicate in fu.UNPROVEN_REDRAWS_SQL and predicate in fu.DROPPED_CANDIDATES_SQL

    def test_both_candidate_reads_are_one_league_one_window_kickoff_past(self):
        """The whole WHERE of each read, in order, so nothing can sit between the predicates: a substring check
        also passes "(m.league_id = %s OR TRUE)". The writes these reads feed carry no league predicate of their
        own; what a lost one does to another league's rows is shown against a real Postgres
        (test_fetch_upcoming_redraw_pg.py: a finished UFC card never stamps / cancels another league's row)."""
        assert _flat(fu.DROPPED_CANDIDATES_SQL).endswith(
            "FROM matches m WHERE m.league_id = %s AND m.status = 'scheduled' AND m.match_date BETWEEN %s AND %s "
            "AND m.match_date < NOW() ORDER BY m.match_date, m.id"
        )
        assert _flat(fu.UNPROVEN_REDRAWS_SQL).endswith(
            "FROM matches m WHERE m.league_id = %s AND m.match_date BETWEEN %s AND %s AND m.match_date < NOW() AND "
            + fu.REDRAW_RELEASE_SQL.format(t="m")
            + f" AND m.metadata->>'espn_status' IS DISTINCT FROM '{fu.DROPPED_FROM_CARD}' ORDER BY m.match_date, m.id"
        )

    def test_the_statements_every_sport_shares_do_not_know_the_fix(self):
        shared = (
            fu.ESPN_CANCELLED_SQL,
            fu.INSERT_SCHEDULED_MATCH_SQL,
            fu.INSERT_FINISHED_MATCH_SQL,
            fu.STATUS_UPDATE_SQL,
            fu.DROPPED_CANDIDATES_SQL,
        )
        for statement in shared:
            assert "reopened" not in statement and " ? " not in statement
        assert "m.status = 'scheduled'" in fu.DROPPED_CANDIDATES_SQL


# ── which sports ──────────────────────────────────────────────────────


class TestOnlyFightCards:
    def test_mma_is_the_one_fight_card_sport(self):
        assert [name for name, cfg in fu.SPORT_CONFIGS.items() if cfg.card_events] == ["mma"]

    @pytest.mark.parametrize("sport", NOT_CARD_SPORTS)
    def test_the_reopen_issues_no_statement_for_another_sport(self, sport):
        assert fu._reopen_redrawn_release(NoStatement(), fu.SPORT_CONFIGS[sport], "row", "401") is False

    @pytest.mark.parametrize("sport", NOT_CARD_SPORTS)
    def test_the_card_sweep_issues_no_statement_for_another_sport(self, sport):
        cfg = fu.SPORT_CONFIGS[sport]
        finished = {"id": "e", "competitions": [_bout() if cfg.is_individual else _ident._comp(state="post")]}
        assert fu._finished_card(finished, cfg) is not None  # a card the MMA sweep would read rows for
        assert fu.cancel_dropped_bouts(NoStatement(), cfg, "league", [finished]) == 0

    def test_the_same_finished_card_makes_the_mma_sweep_read(self):
        finished = {"id": "e", "competitions": [_bout()]}
        with pytest.raises(AssertionError, match="a statement was issued"):
            fu.cancel_dropped_bouts(NoStatement(), MMA, "league", [finished])

    def test_a_tennis_release_espn_lists_again_stays_cancelled(self):
        """The same rows and the same listing as the MMA re-open below: tennis runs neither new statement."""
        cur = Cursor([_row("release", KICKOFF, status="cancelled", metadata=dict(REDRAWN))], sport="tennis")
        assert fu._reconcile_match_row(cur, TENNIS, "401933235", HOME, AWAY, KICKOFF) is True
        assert cur.ran(fu.REDRAW_ROW_SQL) == 0 and cur.ran(fu.REOPEN_REDRAW_SQL) == 0
        assert (cur.rows[0]["status"], cur.rows[0]["metadata"]) == ("cancelled", REDRAWN)


# ── where the re-open sits ────────────────────────────────────────────


class TestReopenInsideReconcile:
    def test_a_release_at_the_parses_slot_is_reopened(self, caplog):
        cur = Cursor([_row("release", KICKOFF, status="cancelled", metadata=dict(REDRAWN))], sport="mma")
        with caplog.at_level(logging.WARNING):
            assert fu._reconcile_match_row(cur, MMA, "401933235", HOME, AWAY, KICKOFF) is True
        row = cur.rows[0]
        assert row["status"] == "scheduled"
        assert row["metadata"] == {"season_type": "regular", fu.REOPENED_KEY: "401928114"}
        assert (cur.ran(fu.REDRAW_ROW_SQL), cur.ran(fu.REOPEN_REDRAW_SQL)) == (1, 1)
        said = [r.getMessage() for r in caplog.records if "Re-opened mma row release" in r.getMessage()]
        assert len(said) == 1 and "401928114" in said[0] and "401933235" in said[0]

    def test_the_row_is_read_and_locked_after_it_was_put_at_the_slot(self):
        # Resolved by its ESPN id two hours off ESPN's kickoff: moved first, then read and locked, then re-opened.
        release = _row("release", KICKOFF - timedelta(hours=2), status="cancelled", espn="401", metadata=dict(REDRAWN))
        cur = Cursor([release], sport="mma")
        assert fu._reconcile_match_row(cur, MMA, "401", HOME, AWAY, KICKOFF) is True
        assert (release["status"], release["match_date"]) == ("scheduled", KICKOFF)
        order = [sql for sql, _ in cur.statements]
        moved = next(i for i, sql in enumerate(order) if sql.startswith("UPDATE matches SET match_date"))
        assert order.index(_flat(fu.REDRAW_ROW_SQL)) > moved
        assert order[-2:] == [_flat(fu.REDRAW_ROW_SQL), _flat(fu.REOPEN_REDRAW_SQL)]

    def test_the_row_lock_is_the_one_a_child_row_insert_does_not_wait_on(self):
        """FOR NO KEY UPDATE: what an UPDATE of the row takes anyway. FOR UPDATE would make every 15-minute
        fixtures sweep wait on (and deadlock with) the odds job's inserts, whose FOR KEY SHARE on the parent match
        it conflicts with. What the lock blocks and lets through is shown against a real Postgres
        (test_fetch_upcoming_redraw_pg.py, TestTheRowLock)."""
        assert fu.REDRAW_ROW_SQL == "SELECT status, metadata FROM matches WHERE id = %s FOR NO KEY UPDATE"

    @pytest.mark.parametrize(
        "status, metadata",
        [
            ("scheduled", {"season_type": "regular"}),
            ("finished", {"result_source": "espn_scoreboard"}),
            ("cancelled", {}),  # an operator's
            ("cancelled", {**REDRAWN, "orphan_of": "twin"}),
            ("cancelled", {**REDRAWN, "status_source": "operator"}),
            ("cancelled", {"status_source": "espn_scoreboard", "espn_status": fu.DROPPED_FROM_CARD}),
        ],
    )
    def test_a_row_that_is_not_a_release_is_read_and_left(self, status, metadata):
        cur = Cursor([_row("row", KICKOFF, status=status, metadata=dict(metadata))], sport="mma")
        assert fu._reconcile_match_row(cur, MMA, "401", HOME, AWAY, KICKOFF) is True
        assert (cur.rows[0]["status"], cur.rows[0]["metadata"]) == (status, metadata)
        assert (cur.ran(fu.REDRAW_ROW_SQL), cur.ran(fu.REOPEN_REDRAW_SQL)) == (1, 0)

    def test_nothing_is_reopened_when_another_row_holds_the_slot(self):
        """A time fork: the id's row cannot be moved onto ESPN's kickoff, so the upsert will write the fork — the
        release is not the row being written and is not even read."""
        release = _row("release", KICKOFF - timedelta(hours=2), status="cancelled", espn="401", metadata=dict(REDRAWN))
        cur = Cursor([release, _row("fork", KICKOFF)], sport="mma")
        assert fu._reconcile_match_row(cur, MMA, "401", HOME, AWAY, KICKOFF) is False
        assert (release["status"], release["metadata"]) == ("cancelled", REDRAWN)
        assert cur.ran(fu.REDRAW_ROW_SQL) == 0 and cur.ran(fu.REOPEN_REDRAW_SQL) == 0

    def test_nothing_is_reopened_when_the_ids_row_holds_the_pair_the_other_way_round(self):
        """A reversed fork: the parse arrives in the fork's order (the caller could not swap it), the id's row is
        the same two fighters reversed, the realignment refuses."""
        release = _row("release", KICKOFF, status="cancelled", espn="401", home=AWAY, away=HOME, metadata=dict(REDRAWN))
        cur = Cursor([release, _row("fork", KICKOFF)], sport="mma")
        assert fu._reconcile_match_row(cur, MMA, "401", HOME, AWAY, KICKOFF) is False
        assert (release["status"], release["metadata"]) == ("cancelled", REDRAWN)
        assert cur.ran(fu.REDRAW_ROW_SQL) == 0 and cur.ran(fu.REOPEN_REDRAW_SQL) == 0

    def test_no_row_resolved_means_no_read(self):
        cur = Cursor([], sport="mma")
        assert fu._reconcile_match_row(cur, MMA, "401", HOME, AWAY, KICKOFF) is True
        assert cur.ran(fu.REDRAW_ROW_SQL) == 0

    def test_a_row_that_vanished_or_a_guard_that_matched_nothing_is_not_a_reopen(self, caplog):
        class Vanished(Cursor):
            def execute(self, sql, params=None):
                super().execute(sql, params)
                if _flat(sql) == _flat(fu.REOPEN_REDRAW_SQL):
                    self._result = []  # the guarded UPDATE matched nothing

        release = _row("release", KICKOFF, status="cancelled", metadata=dict(REDRAWN))
        assert fu._reopen_redrawn_release(Vanished([release], sport="mma"), MMA, "release", "401") is False
        assert any(r.levelname == "ERROR" and "matched nothing" in r.getMessage() for r in caplog.records)
        assert fu._reopen_redrawn_release(Cursor([], sport="mma"), MMA, "gone", "401") is False


# ── a refused result ──────────────────────────────────────────────────


class TestRefusedResult:
    def test_a_fight_card_counts_it_and_logs_the_row_at_error(self, identity_stats, caplog):
        cur = Cursor([_row("retired", KICKOFF, status="cancelled", metadata={"orphan_of": "the-twin"})], sport="mma")
        with caplog.at_level(logging.WARNING), _ident._RecordingPath(finished_returns=0) as rec:
            assert fu._record_result(cur, MMA, "league", _bout(), {"season_type": "regular"}) is False
        assert rec.inserts == ["finished"]
        assert identity_stats == {**_ident.NO_REFUSALS, "results_refused": 1}
        assert fu.identity_exit_code(MMA) == fu.IDENTITY_EXIT_CODE
        assert not any("external_ids" in s for s, _ in cur.updates)  # nothing stamped onto the cancelled row
        refusal = [r for r in caplog.records if r.getMessage().startswith("Refusing the mma result for Home FC")]
        assert [r.levelname for r in refusal] == ["ERROR"]
        assert "ESPN reports the bout final 1-0" in refusal[0].getMessage()
        assert not any("the existing row is 'cancelled' but ESPN reports" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("sport", NOT_CARD_SPORTS)
    def test_every_other_sport_keeps_the_warning_and_counts_nothing(self, identity_stats, caplog, sport):
        cfg = fu.SPORT_CONFIGS[sport]
        cur = Cursor([_row("abandoned", KICKOFF, status="cancelled")], sport=sport)
        comp = _bout() if cfg.is_individual else _ident._comp(state="post")
        with caplog.at_level(logging.WARNING), _ident._RecordingPath(finished_returns=0) as rec:
            assert fu._record_result(cur, cfg, "league", comp, {"season_type": "regular"}) is False
        assert rec.inserts == ["finished"]
        assert identity_stats == _ident.NO_REFUSALS and fu.identity_exit_code(cfg) == 0
        left = [
            r for r in caplog.records if "the existing row is 'cancelled' but ESPN reports a final" in r.getMessage()
        ]
        assert [r.levelname for r in left] == ["WARNING"]
        assert not any(r.getMessage().startswith("Refusing the") for r in caplog.records)

    def test_the_reason_names_what_made_the_cancel_final(self, caplog):
        class Row:
            def __init__(self, metadata):
                self.metadata = metadata

            def execute(self, *args, **kwargs):
                pass

            def fetchone(self):
                return {"id": "row-1", "metadata": self.metadata}

        cases = [
            ({"orphan_of": "twin-9"}, "a duplicate retired by label (metadata.orphan_of twin-9)"),
            # A duplicate that was a re-drawn slot first is a duplicate: its twin is the repair, not a fork.
            (
                {"redrawn_espn_id": "401", "orphan_of": "twin-9"},
                "a duplicate retired by label (metadata.orphan_of twin-9)",
            ),
            ({"redrawn_espn_id": "401"}, "a re-drawn slot of ESPN 401 that was not re-opened"),
            ({}, "cancelled by hand"),
        ]
        for metadata, why in cases:
            caplog.clear()
            fu._count_refused_result(Row(metadata), MMA, "the mma result", HOME, AWAY, KICKOFF, "1-0", "FINAL")
            said = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
            assert len(said) == 1 and "row row-1 at that slot" in said[0] and why in said[0]
        assert fu.IDENTITY_STATS["results_refused"] == len(cases)
