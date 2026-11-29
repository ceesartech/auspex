"""The matches.metadata keys four tools share, written and read on separate
code paths: fetch_upcoming records ESPN's postponements and the bouts a
finished card dropped, repair_fixture_orphans marks ESPN-verified postponed
stale rows and retires fixture forks (orphan_of), mma_stale_bout_cleanup
retires MMA duplicates with the same label and deletes dropped bouts by
fetch_upcoming's marker, and grade_completed_matches voids recs by those keys.
A key spelled differently on one side would leave recs open, or a proof
unread, without a word, so the spellings are pinned against the constants of
the tool that owns each. So are the SHAPES fetch_upcoming writes for the
clean-up to read: a re-drawn slot a finished card stamped (proof for the
clean-up, still final for the upserts) and a re-opened row (never proof)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fu = _load("fetch_upcoming_metadata_keys", "fetch_upcoming.py")
gc = _load("grade_completed_matches_metadata_keys", "grade_completed_matches.py")
rfo = _load("repair_fixture_orphans_metadata_keys", "repair_fixture_orphans.py")
msc = _load("mma_stale_bout_cleanup_metadata_keys", "mma_stale_bout_cleanup.py")


def test_fetch_upcoming_stamps_the_keys_the_grader_reads():
    assert (fu.POSTPONED_KICKOFF_KEY, fu.POSTPONED_AT_KEY) == (gc.POSTPONED_KICKOFF_KEY, gc.POSTPONED_AT_KEY)


def test_repair_fixture_orphans_marks_postponements_with_the_graders_keys():
    sql = rfo.MARK_POSTPONED_SQL
    assert f"'{gc.POSTPONED_KICKOFF_KEY}', %(postponed_kickoff)s" in sql
    assert f"'{gc.POSTPONED_AT_KEY}', %(postponed_at)s" in sql
    assert f"? '{gc.POSTPONED_KICKOFF_KEY}'" in sql  # stamped once, as fetch_upcoming does


def test_a_retired_fork_carries_the_key_the_grader_holds_its_recs_by():
    assert f"'{gc.ORPHAN_OF_KEY}', %(twin)s" in rfo.CANCEL_PINNED_SQL


def test_the_mma_cleanup_retires_a_duplicate_under_the_key_the_grader_holds_its_recs_by():
    assert f"'{gc.ORPHAN_OF_KEY}', %(twin)s" in msc.RETIRE_SQL  # the label, as soccer's CANCEL_PINNED_SQL writes it
    assert "'orphan_note', %(note)s" in msc.RETIRE_SQL and "'orphan_note', %(note)s" in rfo.CANCEL_PINNED_SQL
    assert f"? '{gc.ORPHAN_OF_KEY}'" in msc.RETIRE_SQL  # never labelled twice
    assert f"? '{gc.ORPHAN_OF_KEY}'" in msc.DELETE_SQL  # and a labelled row is never deleted
    assert msc.gc.ORPHAN_OF_KEY == gc.ORPHAN_OF_KEY == "orphan_of"  # the classification reads the same constant


def test_the_mma_cleanups_delete_proof_is_the_marker_fetch_upcoming_stamps():
    assert f"m.metadata->>'espn_status' = '{fu.DROPPED_FROM_CARD}'" in msc.DELETE_SQL
    assert "m.metadata->>'status_source' = 'espn_scoreboard'" in msc.DELETE_SQL
    assert msc.STATUS_SOURCE_ESPN == "espn_scoreboard"
    proof = {"espn_status": fu.DROPPED_FROM_CARD, "status_source": msc.STATUS_SOURCE_ESPN}
    assert msc.drop_proof(proof)
    # the shape the tool takes as proof is one fetch_upcoming itself reads as ESPN's own cancel ...
    assert fu.espn_cancelled("cancelled", proof) and fu.DROPPED_FROM_CARD in fu.ESPN_CANCEL_STATUSES
    assert f"'{msc.STATUS_SOURCE_ESPN}'" in fu.ESPN_CANCELLED_SQL
    # ... and no other ESPN status is: ESPN's STATUS_CANCELED on a bout is held for a person, never deleted
    for status in set(fu.ESPN_CANCEL_STATUSES) - {fu.DROPPED_FROM_CARD}:
        assert not msc.drop_proof({**proof, "espn_status": status})
    assert f"'{msc.REDRAWN_KEY}'" in fu.ESPN_CANCELLED_SQL  # the re-draw marker the tool names its anomaly by


def test_a_redrawn_slot_a_finished_card_stamped_is_proof_for_the_cleanup_and_final_for_the_upserts():
    """The shape fetch_upcoming.cancel_dropped_bouts stamps on a re-draw release its finished card does not list:
    the drop marker beside the re-draw marker. Two tools read it and must keep reading it differently: the
    clean-up as ESPN's never-fought proof (it deletes the row), both upserts as final (espn_cancelled is False, so
    they never revive it; only a re-open does)."""
    stamped = {
        "espn_status": fu.DROPPED_FROM_CARD,
        "status_source": msc.STATUS_SOURCE_ESPN,
        "dropped_from_event": "600061268",
        msc.REDRAWN_KEY: "401928114",
    }
    assert msc.drop_proof(stamped)
    assert not fu.espn_cancelled("cancelled", stamped) and fu.redraw_release("cancelled", stamped)
    # the release before any card spoke for it: no proof, so the clean-up reports it (redrawn_unproven)
    bare = {msc.REDRAWN_KEY: "401928114"}
    assert not msc.drop_proof(bare) and fu.redraw_release("cancelled", bare)
    # one key, spelled once on each side: the marker the release writes is the one the clean-up names it by
    assert f"{{t}}.metadata ? '{msc.REDRAWN_KEY}'" in fu.REDRAW_RELEASE_SQL
    assert f"'{msc.REDRAWN_KEY}'" in fu.REDRAW_RELEASE_SQL.format(t="matches")


def test_a_reopened_row_can_never_read_as_proof_or_as_a_release():
    """A re-open (fetch_upcoming._reopen_redrawn_release) must take off every key the clean-up's proof and the
    release predicate read, or a bout ESPN lists again, and that is then fought, could be deleted as 'dropped'."""
    assert {"espn_status", "status_source", msc.REDRAWN_KEY} <= set(fu.REOPEN_CLEARS)
    stamped = {
        "espn_status": fu.DROPPED_FROM_CARD,
        "status_source": msc.STATUS_SOURCE_ESPN,
        "dropped_from_event": "600061268",
        "cancelled_espn_id": "401928114",
        msc.REDRAWN_KEY: "401928114",
        "season_type": "regular",
    }
    reopened = {k: v for k, v in stamped.items() if k not in fu.REOPEN_CLEARS} | {fu.REOPENED_KEY: "401928114"}
    assert reopened == {"season_type": "regular", fu.REOPENED_KEY: "401928114"}
    for status in ("scheduled", "cancelled"):  # whatever is done to the row's status afterwards
        assert not msc.drop_proof(reopened) and not fu.redraw_release(status, reopened)
    # the history key is its own key: it is neither the re-draw marker nor proof, and nothing reads it as one
    assert fu.REOPENED_KEY != msc.REDRAWN_KEY and fu.REOPENED_KEY not in fu.REOPEN_CLEARS
    assert not msc.drop_proof({fu.REOPENED_KEY: "401928114"})
    assert fu.REOPENED_KEY not in fu.ESPN_CANCELLED_SQL and fu.REOPENED_KEY not in fu.REDRAW_RELEASE_SQL
    # re-opened, then dropped by the finished card (the existing scheduled-row cancel): proof again, with history
    dropped_again = {**reopened, "espn_status": fu.DROPPED_FROM_CARD, "status_source": msc.STATUS_SOURCE_ESPN}
    assert msc.drop_proof(dropped_again) and fu.espn_cancelled("cancelled", dropped_again)
    # re-opened, then released again: both keys, no proof
    released_again = {**reopened, msc.REDRAWN_KEY: "401928114"}
    assert not msc.drop_proof(released_again) and fu.redraw_release("cancelled", released_again)
