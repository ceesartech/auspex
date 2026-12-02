"""scripts/mma_stale_bout_cleanup.py without a database: the pure classification
(every branch of its rules, and their order), the twin selection, the ack list,
the backup soak, the caps, the remedies, the exit-code precedence, the
arguments, what a delete reaches in a foreign-key catalog, the two write
statements' guards against the classification (a guard that refuses is always
drift), the Telegram page text and the plain-text sender it goes through."""

from __future__ import annotations

import gzip
import importlib.util
import logging
import os
import re
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("psycopg2")

REPO = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
_spec = importlib.util.spec_from_file_location("mma_stale_bout_cleanup_unit", SCRIPTS_DIR / "mma_stale_bout_cleanup.py")
msc = importlib.util.module_from_spec(_spec)
sys.modules["mma_stale_bout_cleanup_unit"] = msc
_spec.loader.exec_module(msc)

T0 = datetime(2026, 11, 7, 22, 0, tzinfo=timezone.utc)
ROW = "0f6e52e8-5fe8-4fdd-b5a4-7150bbdd76b5"
TWIN = "a0c2b9f2-ad1d-4627-ba82-bac855411935"
OTHER = "00e76830-402d-467b-a42b-93b08bca32b0"
HOME = "11111111-1111-4111-8111-111111111111"
AWAY = "22222222-2222-4222-8222-222222222222"
PROOF = {
    "espn_status": "DROPPED_FROM_CARD",
    "status_source": "espn_scoreboard",
    "dropped_from_event": "600061268",
    "cancelled_espn_id": "401928121",
    "season_type": "regular",
}
ORPHAN = {"orphan_of": TWIN, "orphan_note": "mma_stale_bout_cleanup 2026-11-28: duplicate of the finished bout"}
INTACT = msc.OrphanTarget(True, "finished", True)


def facts(**kw) -> "msc.Facts":
    """A dropped bout the tool deletes, unless `kw` says otherwise."""
    base = dict(
        id=ROW,
        status="cancelled",
        match_date=T0,
        updated_at=T0 + timedelta(hours=6),
        home_team_id=HOME,
        away_team_id=AWAY,
        home="Gabriel Lorenço",
        away="Alvin Hines",
        metadata=dict(PROOF),
        home_athlete_id="5001",
        away_athlete_id="5002",
    )
    base.update(kw)
    return msc.Facts(**base)


def twin(hours=2.0, twin_id=TWIN, home_score=1, away_score=0, **kw) -> "msc.Twin":
    return msc.Twin(twin_id, T0 + timedelta(hours=hours), home_score, away_score, **kw)


def via(status="lost", match_id=TWIN) -> "msc.RecVia":
    return msc.RecVia("591bb5fe-9729-48c3-bf75-f657c367762b", status, match_id)


def other_bout(shared="home", athlete="5003") -> "msc.OtherBout":
    return msc.OtherBout(OTHER, shared, "33333333-3333-4333-8333-333333333333", athlete)


def fork(**kw) -> "msc.Facts":
    """A scheduled duplicate of a finished bout that a settled rec pins: the tool retires it."""
    base = dict(status="scheduled", metadata={}, twins=(twin(),), recs_via_prediction=(via(),))
    base.update(kw)
    return facts(**base)


PAIR = (msc.PairRow(OTHER, "scheduled", T0 + timedelta(hours=30)),)

# (what, facts, action, reason, twin id): every branch of classify(), in rule order; the cases marked "beats" give
# a row that ALSO matches a later rule, so the order itself is pinned.
TRUTH = [
    # 1. an open rec, by either route, before everything else
    ("a pending rec filed on the row", facts(recs_by_match=("pending",)), "ANOMALY", "open_rec", None),
    ("a placed rec filed on the row", facts(recs_by_match=("void", "placed")), "ANOMALY", "open_rec", None),
    ("a pending rec via a prediction", facts(recs_via_prediction=(via("pending"),)), "ANOMALY", "open_rec", None),
    ("a placed rec via a prediction", fork(recs_via_prediction=(via(), via("placed"))), "ANOMALY", "open_rec", None),
    (
        "open rec beats the retired label",
        facts(metadata={**PROOF, **ORPHAN}, orphan_target=INTACT, recs_by_match=("pending",)),
        "ANOMALY",
        "open_rec",
        None,
    ),
    (
        "open rec beats a stale status",
        facts(status="postponed", recs_by_match=("placed",)),
        "ANOMALY",
        "open_rec",
        None,
    ),
    ("open rec beats the retire", fork(recs_via_prediction=(via("pending"),)), "ANOMALY", "open_rec", None),
    # 2. the duplicate label
    (
        "a retired duplicate whose twin is intact",
        facts(metadata=dict(ORPHAN), orphan_target=INTACT),
        "KEEP",
        "retired_duplicate",
        TWIN,
    ),
    (
        "a retired duplicate is kept even with drop proof (never deleted)",
        facts(metadata={**PROOF, **ORPHAN}, orphan_target=INTACT),
        "KEEP",
        "retired_duplicate",
        TWIN,
    ),
    (
        "the label's twin is gone",
        facts(metadata=dict(ORPHAN), orphan_target=msc.OrphanTarget(False)),
        "ANOMALY",
        "orphan_label_inconsistent",
        None,
    ),
    (
        "the label's twin was never looked up",
        facts(metadata=dict(ORPHAN), orphan_target=None),
        "ANOMALY",
        "orphan_label_inconsistent",
        None,
    ),
    (
        "the label's twin is not finished",
        facts(metadata=dict(ORPHAN), orphan_target=msc.OrphanTarget(True, "scheduled", True)),
        "ANOMALY",
        "orphan_label_inconsistent",
        None,
    ),
    (
        "the label's twin is another pairing",
        facts(metadata=dict(ORPHAN), orphan_target=msc.OrphanTarget(True, "finished", False)),
        "ANOMALY",
        "orphan_label_inconsistent",
        None,
    ),
    (
        "a labelled row that is not cancelled (beats the retire it would otherwise get)",
        fork(metadata=dict(ORPHAN), orphan_target=INTACT),
        "ANOMALY",
        "orphan_label_inconsistent",
        None,
    ),
    (
        "the label beats a stale status",
        facts(status="postponed", metadata=dict(ORPHAN), orphan_target=INTACT),
        "ANOMALY",
        "orphan_label_inconsistent",
        None,
    ),
    # 3. only scheduled and cancelled rows are the tool's
    ("left live", facts(status="live"), "ANOMALY", "stale_live", None),
    ("left postponed (beats the retire)", fork(status="postponed"), "ANOMALY", "stale_postponed", None),
    ("a status nobody knows", facts(status="abandoned"), "ANOMALY", "stale_unknown_status", None),
    ("no status at all (NULL passes the column's CHECK)", facts(status=None), "ANOMALY", "stale_unknown_status", None),
    (
        "no status at all beats the retire",
        fork(status=None),
        "ANOMALY",
        "stale_unknown_status",
        None,
    ),
    ("no home fighter", facts(home_team_id=None), "ANOMALY", "missing_fighter", None),
    ("no away fighter (beats the retire)", fork(away_team_id=None), "ANOMALY", "missing_fighter", None),
    # 4. a duplicate of a finished bout
    ("a settled rec filed on the duplicate", fork(recs_by_match=("void",)), "ANOMALY", "rec_filed_on_duplicate", TWIN),
    ("a history row filed on the duplicate", fork(history_by_match=1), "ANOMALY", "rec_filed_on_duplicate", TWIN),
    (
        "filed-on-duplicate beats filed-elsewhere and an ESPN id",
        fork(recs_by_match=("lost",), recs_via_prediction=(via(match_id=OTHER),), espn_id="401933235"),
        "ANOMALY",
        "rec_filed_on_duplicate",
        TWIN,
    ),
    (
        "the pinning rec is filed on a third row",
        fork(recs_via_prediction=(via(), via(match_id=OTHER))),
        "ANOMALY",
        "rec_filed_elsewhere",
        TWIN,
    ),
    (
        "the pinning rec is filed nowhere",
        fork(recs_via_prediction=(via(match_id=None),)),
        "ANOMALY",
        "rec_filed_elsewhere",
        TWIN,
    ),
    (
        "filed-elsewhere beats an ESPN id",
        fork(recs_via_prediction=(via(match_id=OTHER),), espn_id="401933235"),
        "ANOMALY",
        "rec_filed_elsewhere",
        TWIN,
    ),
    ("a duplicate that still holds an ESPN id", fork(espn_id="401933235"), "ANOMALY", "duplicate_with_espn_id", TWIN),
    (
        "an ESPN id beats unpinned",
        fork(espn_id="401933235", recs_via_prediction=()),
        "ANOMALY",
        "duplicate_with_espn_id",
        TWIN,
    ),
    ("a duplicate no rec pins", fork(recs_via_prediction=()), "ANOMALY", "unpinned_duplicate", TWIN),
    (
        "a dropped row with a finished twin and no rec is never deleted",
        facts(twins=(twin(),)),
        "ANOMALY",
        "unpinned_duplicate",
        TWIN,
    ),
    (
        "a pinned duplicate with no updated_at is never written (the guard and the soak both read it)",
        fork(updated_at=None),
        "ANOMALY",
        "no_updated_at",
        TWIN,
    ),
    (
        "unpinned beats a missing updated_at",
        fork(updated_at=None, recs_via_prediction=()),
        "ANOMALY",
        "unpinned_duplicate",
        TWIN,
    ),
    ("a scheduled pinned duplicate", fork(), "RETIRE", "pinned_duplicate", TWIN),
    ("a cancelled pinned duplicate", fork(status="cancelled"), "RETIRE", "pinned_duplicate", TWIN),
    (
        "a pinned duplicate with drop proof is retired, not deleted",
        facts(twins=(twin(),), recs_via_prediction=(via("void"),)),
        "RETIRE",
        "pinned_duplicate",
        TWIN,
    ),
    (
        "a pinned duplicate of a draw",
        fork(twins=(twin(home_score=None, away_score=None, no_winner="draw"),)),
        "RETIRE",
        "pinned_duplicate",
        TWIN,
    ),
    (
        "the twin wins over another row for the pair (two forks of one bout)",
        fork(pair_rows=PAIR),
        "RETIRE",
        "pinned_duplicate",
        TWIN,
    ),
    # 5. several finished rows that do not agree
    (
        "twins that disagree on the score (beats a pair row)",
        fork(twins=(twin(1), twin(3, OTHER, 0, 1)), pair_rows=PAIR),
        "ANOMALY",
        "ambiguous_twin",
        None,
    ),
    ("twins that tie on distance", fork(twins=(twin(2), twin(-2, OTHER))), "ANOMALY", "ambiguous_twin", None),
    (
        "a draw twin and a no-contest twin",
        fork(
            twins=(
                twin(1, home_score=None, away_score=None, no_winner="draw"),
                twin(3, OTHER, None, None, no_winner="no_contest"),
            )
        ),
        "ANOMALY",
        "ambiguous_twin",
        None,
    ),
    # 6. no twin, but another row for the two fighters nearby
    ("a dropped row with a pair row nearby", facts(pair_rows=PAIR), "ANOMALY", "pair_row_nearby", None),
    ("a scheduled row with a pair row nearby", fork(twins=(), pair_rows=PAIR), "ANOMALY", "pair_row_nearby", None),
    (
        "a pair row beats the rec home",
        facts(pair_rows=PAIR, recs_by_match=("void",)),
        "ANOMALY",
        "pair_row_nearby",
        None,
    ),
    # 7. scheduled, no result anywhere
    ("a scheduled row with no result", fork(twins=(), recs_via_prediction=()), "ANOMALY", "scheduled_no_result", None),
    (
        "a scheduled row with a settled rec is still not junk",
        fork(twins=(), recs_by_match=("void",)),
        "ANOMALY",
        "scheduled_no_result",
        None,
    ),
    (
        "a finished row without a result of either kind is no twin",
        fork(twins=(twin(home_score=None, away_score=None),)),
        "ANOMALY",
        "scheduled_no_result",
        None,
    ),
    # 8. cancelled, no twin. A rec filed on the row is its home only once the row has passed every check a DELETE
    #    passes (another rec filed elsewhere through its prediction does not unseat it: "the rec home beats another
    #    rec filed elsewhere"): the grader voids every open rec on a cancelled row 72 h after kickoff, so a rec
    #    proves nothing, and a fought bout whose result missed its row must stay an anomaly whether or not it
    #    carried a rec.
    ("a void rec filed on the row", facts(recs_by_match=("void",)), "KEEP", "rec_home", None),
    ("a history row filed on the row", facts(history_by_match=2), "KEEP", "rec_home", None),
    (
        "the rec home whose rec's prediction sits on the row too (prod's Holland v Smith)",
        facts(recs_by_match=("void",), recs_via_prediction=(via("void", ROW),)),
        "KEEP",
        "rec_home",
        None,
    ),
    (
        "the rec home beats another rec filed elsewhere",
        facts(recs_by_match=("void",), recs_via_prediction=(via(match_id=OTHER),)),
        "KEEP",
        "rec_home",
        None,
    ),
    (
        "the rec home (a history row) beats a rec filed elsewhere",
        facts(history_by_match=1, recs_via_prediction=(via(match_id=OTHER),)),
        "KEEP",
        "rec_home",
        None,
    ),
    (
        "the rec home beats a rec filed on no row",
        facts(recs_by_match=("void",), recs_via_prediction=(via("void", ROW), via(match_id=None))),
        "KEEP",
        "rec_home",
        None,
    ),
    (
        "the rec home of a re-drawn slot a finished card proved absent",
        facts(metadata={**PROOF, "redrawn_espn_id": "401928114"}, recs_by_match=("void",)),
        "KEEP",
        "rec_home",
        None,
    ),
    (
        "the rec home is not written, so it needs no updated_at",
        facts(updated_at=None, history_by_match=1),
        "KEEP",
        "rec_home",
        None,
    ),
    (
        "a rec does not make a home of a re-drawn slot without proof (nor does an ESPN id on it)",
        facts(metadata={"redrawn_espn_id": "1"}, espn_id="1", recs_by_match=("lost",)),
        "ANOMALY",
        "redrawn_unproven",
        None,
    ),
    (
        "a void rec on a re-drawn slot without proof (the fought bout prod was left with, had it carried a rec)",
        facts(
            metadata={"season_type": "regular", "redrawn_espn_id": "401928114"},
            espn_id="401933235",
            recs_by_match=("void",),
            recs_via_prediction=(via("void", ROW),),
        ),
        "ANOMALY",
        "redrawn_unproven",
        None,
    ),
    (
        "a void rec on an operator's cancel",
        facts(metadata={}, recs_by_match=("void",)),
        "ANOMALY",
        "cancel_unproven",
        None,
    ),
    (
        "a void rec on ESPN's own STATUS_CANCELED",
        facts(metadata={**PROOF, "espn_status": "STATUS_CANCELED"}, recs_by_match=("void",)),
        "ANOMALY",
        "cancel_unproven",
        None,
    ),
    (
        "a history row on a cancel without proof",
        facts(metadata={}, history_by_match=1),
        "ANOMALY",
        "cancel_unproven",
        None,
    ),
    (
        "a rec on a dropped row that still holds an ESPN id",
        facts(espn_id="401933235", recs_by_match=("void",)),
        "ANOMALY",
        "dropped_with_espn_id",
        None,
    ),
    (
        "a rec on a dropped row whose fighter may have fought the other one under a second fighter row",
        facts(other_bouts=(other_bout("home", None),), recs_by_match=("void",)),
        "ANOMALY",
        "possible_second_spelling",
        None,
    ),
    (
        "a settled rec via a prediction, filed elsewhere",
        facts(recs_via_prediction=(via(match_id=OTHER),)),
        "ANOMALY",
        "rec_filed_elsewhere",
        None,
    ),
    (
        "filed-elsewhere beats missing proof",
        facts(metadata={}, recs_via_prediction=(via(),)),
        "ANOMALY",
        "rec_filed_elsewhere",
        None,
    ),
    (
        "a re-drawn slot without proof",
        facts(metadata={"season_type": "regular", "redrawn_espn_id": "401928114"}),
        "ANOMALY",
        "redrawn_unproven",
        None,
    ),
    (
        "a re-drawn slot without proof that holds an ESPN id (proof is asked first)",
        facts(metadata={"redrawn_espn_id": "401928114"}, espn_id="401933235"),
        "ANOMALY",
        "redrawn_unproven",
        None,
    ),
    ("an operator's cancel", facts(metadata={}), "ANOMALY", "cancel_unproven", None),
    (
        "ESPN's own STATUS_CANCELED is not proof",
        facts(metadata={**PROOF, "espn_status": "STATUS_CANCELED"}),
        "ANOMALY",
        "cancel_unproven",
        None,
    ),
    (
        "the marker from another source is not proof",
        facts(metadata={**PROOF, "status_source": "repair_fixture_orphans"}),
        "ANOMALY",
        "cancel_unproven",
        None,
    ),
    ("a dropped row that holds an ESPN id", facts(espn_id="401933235"), "ANOMALY", "dropped_with_espn_id", None),
    (
        "an ESPN id beats the second-spelling guard",
        facts(espn_id="401933235", other_bouts=(other_bout(athlete=None),)),
        "ANOMALY",
        "dropped_with_espn_id",
        None,
    ),
    (
        "our home fighter met someone without an athlete id",
        facts(other_bouts=(other_bout("home", None),)),
        "ANOMALY",
        "possible_second_spelling",
        None,
    ),
    (
        "our home fighter met someone, and our away fighter has no athlete id",
        facts(away_athlete_id=None, other_bouts=(other_bout("home", "5003"),)),
        "ANOMALY",
        "possible_second_spelling",
        None,
    ),
    (
        "our away fighter met someone, and our home fighter has no athlete id",
        facts(home_athlete_id=None, other_bouts=(other_bout("away", "5003"),)),
        "ANOMALY",
        "possible_second_spelling",
        None,
    ),
    (
        "the someone carries our other fighter's athlete id",
        facts(other_bouts=(other_bout("home", "5002"),)),
        "ANOMALY",
        "possible_second_spelling",
        None,
    ),
    (
        "one clean replacement and one doubtful",
        facts(other_bouts=(other_bout("home", "5003"), other_bout("away", None))),
        "ANOMALY",
        "possible_second_spelling",
        None,
    ),
    (
        "a dropped bout with no updated_at is never written",
        facts(updated_at=None),
        "ANOMALY",
        "no_updated_at",
        None,
    ),
    (
        "a second-spelling question beats a missing updated_at",
        facts(updated_at=None, other_bouts=(other_bout("home", None),)),
        "ANOMALY",
        "possible_second_spelling",
        None,
    ),
    ("a dropped bout", facts(), "DELETE", "dropped_from_card", None),
    (
        "a dropped bout whose fighter met a different, identified opponent",
        facts(other_bouts=(other_bout("home", "5003"), other_bout("away", "5004"))),
        "DELETE",
        "dropped_from_card",
        None,
    ),
    (
        "a fighter without an athlete id who is not the one compared",
        facts(home_athlete_id=None, other_bouts=(other_bout("home", "5003"),)),
        "DELETE",
        "dropped_from_card",
        None,
    ),
    (
        "a re-drawn slot a finished card proved absent",
        facts(metadata={**PROOF, "redrawn_espn_id": "401928114"}),
        "DELETE",
        "dropped_from_card",
        None,
    ),
]


@pytest.mark.parametrize("what, f, action, reason, twin_id", TRUTH, ids=[t[0] for t in TRUTH])
def test_classify_truth_table(what, f, action, reason, twin_id):
    assert msc.classify(f) == msc.Decision(action, reason, twin_id)


def test_the_truth_table_reaches_every_anomaly_reason_and_each_has_a_remedy():
    reached = {reason for _what, _f, action, reason, _twin in TRUTH if action == "ANOMALY"}
    assert reached == set(msc.REMEDIES)
    for reason, sentence in msc.REMEDIES.items():
        assert sentence.endswith("review, then add it to the ack list") or ".py" in sentence, reason
    assert {action for _w, _f, action, _r, _t in TRUTH} == {"DELETE", "RETIRE", "KEEP", "ANOMALY"}


def test_the_remedies_the_design_names():
    r = msc.REMEDIES
    backfill = (
        "backfill that card: backfill_results.py --sport mma --dates <dates> (dry run, then --apply --expect-plan)"
    )
    assert r["scheduled_no_result"].startswith(backfill) and r["redrawn_unproven"] == r["scheduled_no_result"]
    # a backfill of the wrong day leaves the row as it was: the sentence must not send that operator to the ack list
    assert "results=0 read no card (the wrong days)" in r["scheduled_no_result"]
    assert r["scheduled_no_result"].endswith(
        "if the card was read and the row does not change, review, then add it to the ack list"
    )
    assert "compute_features_mma.py --all-finished --force" in r["scheduled_no_result"]  # what the MMA wrapper runs
    # merge_mma_fighters.py folds only into a finished row: the sentence must not send a person there for two rows
    # of which neither is
    assert r["pair_row_nearby"] == (
        "one bout on two rows: if the other row is finished, merge_mma_fighters.py with a reviewed fold (it folds "
        "only into a finished row); if not, a person removes one of the two in a reviewed write; a real second "
        f"bout: {msc._ACK}"
    )
    for part in ("repair_fixture_orphans.py --sport mma dry run", "--expect-rows", "merge_delete", "--hold-list"):
        assert part in r["unpinned_duplicate"]
    assert "grade_completed_matches.py --match-id <twin>" in r["unpinned_duplicate"]
    assert r["unpinned_duplicate"].endswith("check that card's fetch_upcoming logs")
    assert r["possible_second_spelling"].startswith("one fighter under two rows? merge_mma_fighters.py")
    for sentence in (r["open_rec"], msc.OPEN_REC_BACKFILL, msc.OPEN_REC_MANUAL):
        assert "ack list" not in sentence and sentence.endswith("never acked") and ".py" in sentence
    assert "repair_stranded_recs.py --sport mma" in r["open_rec"]
    assert msc.UNPINNED_NO_WINNER.endswith("review, then add it to the ack list")


# --- the remedy for one row: the sentence, with the row's own values ------------------------------------------------


def _planned(f) -> "msc.Planned":
    (p,) = msc.plan_rows([f], {})
    return p


def test_card_days_names_both_days_a_utc_kickoff_can_be_filed_under():
    # ESPN files a card under its US date. The 2026-11-07 card's early bouts are at 22:00Z that day, its main card
    # at 01:00Z on the 8th (scratchpad payload sb_20261107.json): the kickoff's UTC date alone is the wrong day.
    assert msc.card_days(datetime(2026, 11, 8, 1, 0, tzinfo=timezone.utc)) == "2026-11-07,2026-11-08"
    assert msc.card_days(datetime(2026, 11, 7, 22, 0, tzinfo=timezone.utc)) == "2026-11-06,2026-11-07"
    assert msc.card_days(datetime(2027, 1, 1, 3, 0, tzinfo=timezone.utc)) == "2026-12-31,2027-01-01"
    # a kickoff carried in another zone is read in UTC, as the ROW line prints it: 05:00 JST on the 8th is 20:00Z on
    # the 7th, so its own date (the 8th) would name the wrong pair of days
    tokyo = timezone(timedelta(hours=9))
    assert msc.card_days(datetime(2026, 11, 8, 5, 0, tzinfo=tokyo)) == "2026-11-06,2026-11-07"
    assert msc.card_days(datetime(2026, 11, 8, 10, 0, tzinfo=tokyo)) == "2026-11-07,2026-11-08"  # 01:00Z on the 8th


def test_the_backfill_remedy_carries_the_cards_days_not_a_placeholder():
    late = facts(metadata={"redrawn_espn_id": "401911641"}, match_date=datetime(2026, 11, 8, 1, 0, tzinfo=timezone.utc))
    sentence = msc.remedy(_planned(late))
    assert sentence.startswith(
        "backfill that card: backfill_results.py --sport mma --dates 2026-11-07,2026-11-08 (dry run, then --apply "
        "--expect-plan); "
    )
    assert "<" not in sentence
    never = fork(twins=(), recs_via_prediction=())  # scheduled_no_result, kickoff 2026-11-07T22:00Z
    assert "--dates 2026-11-06,2026-11-07 " in msc.remedy(_planned(never))


def test_the_remedy_names_the_twin():
    sentence = msc.remedy(_planned(fork(recs_via_prediction=())))
    assert f"grade_completed_matches.py --match-id {TWIN};" in sentence and "<twin>" not in sentence
    assert "listing exactly this row as merge_delete" in sentence


def test_an_unpinned_duplicate_of_a_bout_with_no_winner_is_not_sent_to_a_merge_the_tool_cannot_plan():
    # repair_fixture_orphans.py reads a twin only with both scores: for this row its plan is delete_no_twin, so
    # an --expect-rows list that says merge_delete (the usual sentence) would refuse.
    draw = fork(recs_via_prediction=(), twins=(twin(home_score=None, away_score=None, no_winner="draw"),))
    p = _planned(draw)
    assert p.decision == msc.Decision("ANOMALY", "unpinned_duplicate", TWIN)
    sentence = msc.remedy(p)
    assert sentence == msc.UNPINNED_NO_WINNER.replace("<twin>", TWIN)
    assert "delete_no_twin" in sentence and "merge_delete" not in sentence and "ack list" in sentence


OPEN_REC_ROWS = [
    # (what, facts, the sentence): repair_stranded_recs.py plans a rec only in the first two
    ("a pending rec on a scheduled duplicate of a scored bout", fork(recs_by_match=("pending",)), "twin"),
    (
        "a pending rec on a retired duplicate",
        fork(status="cancelled", metadata=dict(ORPHAN), orphan_target=INTACT, recs_by_match=("pending",)),
        "twin",
    ),
    (
        "a pending rec on a scheduled row with no result anywhere (repair_stranded_recs plans nothing: no twin)",
        fork(twins=(), recs_via_prediction=(), recs_by_match=("pending",)),
        "backfill",
    ),
    (
        "a placed rec on a scheduled row with no result anywhere (the backfill's grader settles placed too)",
        fork(twins=(), recs_via_prediction=(), recs_by_match=("placed",)),
        "backfill",
    ),
    (
        "a placed rec on a duplicate (repair_stranded_recs reads only pending)",
        fork(recs_by_match=("placed",)),
        "manual",
    ),
    (
        "a pending rec on a duplicate of a bout with no winner (repair_stranded_recs wants both scores)",
        fork(recs_by_match=("pending",), twins=(twin(home_score=None, away_score=None, no_winner="draw"),)),
        "manual",
    ),
    (
        "a pending rec whose bout sits finished on a reversed row (a backfill writes nothing new)",
        fork(twins=(), recs_via_prediction=(), recs_by_match=("pending",), pair_rows=PAIR),
        "manual",
    ),
    (
        "an open rec that reaches the row only through its prediction",
        fork(recs_via_prediction=(via("pending"),)),
        "manual",
    ),
    ("a pending rec on a cancelled row the grader has not voided", facts(recs_by_match=("pending",)), "manual"),
    (
        "twins that disagree",
        fork(recs_by_match=("pending",), twins=(twin(1), twin(3, OTHER, 0, 1))),
        "manual",
    ),
    (
        "a pending rec here and an open rec filed on another row (the rec repair settles only the first)",
        fork(recs_by_match=("pending",), recs_via_prediction=(via("pending", OTHER),)),
        "manual",
    ),
    (
        "a pending rec on a plain cancelled row with a scored twin (the rec repair reads no such row)",
        facts(twins=(twin(),), recs_by_match=("pending",)),
        "manual",
    ),
    (
        "no result anywhere, and an open rec filed on another row (a backfill settles only the one filed here)",
        fork(twins=(), recs_by_match=("pending",), recs_via_prediction=(via("pending", OTHER),)),
        "manual",
    ),
    (
        "a pending rec beside a settled one on a scheduled duplicate (only the open recs decide)",
        fork(recs_by_match=("pending", "lost")),
        "twin",
    ),
]


@pytest.mark.parametrize("what, f, which", OPEN_REC_ROWS, ids=[r[0] for r in OPEN_REC_ROWS])
def test_the_open_rec_remedy_names_a_tool_that_plans_this_row(what, f, which):
    p = _planned(f)
    assert p.decision == msc.Decision("ANOMALY", "open_rec")
    want = {"twin": msc.REMEDIES["open_rec"], "backfill": msc.OPEN_REC_BACKFILL, "manual": msc.OPEN_REC_MANUAL}[which]
    assert msc.open_rec_remedy(f) == want
    sentence = msc.remedy(p)
    assert "<" not in sentence and sentence.endswith("never acked")
    if which == "twin":
        assert f"settle it from the twin {TWIN} with repair_stranded_recs.py --sport mma" in sentence
    elif which == "backfill":
        assert "backfill_results.py --sport mma --dates 2026-11-06,2026-11-07 " in sentence
        assert "repair_stranded_recs" not in sentence
    else:
        assert (
            "no tool settles it as it stands" in sentence and "set a 'placed' rec back to 'pending' first" in sentence
        )


def test_every_remedy_ends_in_a_tool_or_the_ack_list_and_leaves_no_placeholder_behind():
    seen = set()
    for what, f, _action, _reason, _twin in TRUTH:
        p = _planned(f)
        if p.decision.action != "ANOMALY":
            continue
        sentence = msc.remedy(p)
        seen.add(p.decision.reason)
        assert "<dates>" not in sentence and "<twin>" not in sentence, what
        assert sentence.endswith("review, then add it to the ack list") or ".py" in sentence, what
    assert seen == set(msc.REMEDIES)


# --- the twin selection ---------------------------------------------------------------------------------------------


def test_select_twin():
    assert msc.select_twin([], T0) == (None, "none")
    one = twin(2)
    assert msc.select_twin([one], T0) == (one, "ok")
    near, far = twin(-1.5), twin(40, OTHER)
    assert msc.select_twin([far, near], T0) == (near, "ok")  # the same score: the nearer one
    assert msc.select_twin([twin(2), twin(-2, OTHER)], T0) == (None, "ambiguous")  # a tie, equal scores or not
    assert msc.select_twin([twin(1), twin(5, OTHER, 0, 1)], T0) == (None, "ambiguous")
    draw = twin(3, home_score=None, away_score=None, no_winner="draw")
    assert msc.select_twin([draw], T0) == (draw, "ok")
    nc = twin(5, OTHER, None, None, no_winner="no_contest")
    assert msc.select_twin([draw, nc], T0) == (None, "ambiguous")
    assert msc.select_twin([draw, twin(5, OTHER, None, None, no_winner="draw")], T0) == (draw, "ok")


def test_a_finished_row_without_a_result_is_never_a_twin():
    half = twin(home_score=1, away_score=None)
    odd = twin(home_score=None, away_score=None, no_winner="abandoned")  # not one of the grader's kinds
    assert not msc.has_result(half) and not msc.has_result(odd)
    assert msc.select_twin([half, odd], T0) == (None, "none")
    scored = twin(4, OTHER)
    assert msc.select_twin([half, scored], T0) == (scored, "ok")  # and it does not make a real twin ambiguous


def test_drop_proof_is_espns_card_marker_and_nothing_else():
    assert msc.drop_proof(PROOF) and msc.drop_proof({**PROOF, "redrawn_espn_id": "1"})
    assert not msc.drop_proof({**PROOF, **ORPHAN})
    for key in ("espn_status", "status_source"):
        assert not msc.drop_proof({k: v for k, v in PROOF.items() if k != key})
    assert not msc.drop_proof({**PROOF, "espn_status": "STATUS_ABANDONED"})
    assert msc.fu.DROPPED_FROM_CARD == "DROPPED_FROM_CARD" and msc.STATUS_SOURCE_ESPN == "espn_scoreboard"


# --- the ack list ---------------------------------------------------------------------------------------------------


def _acks(tmp_path, *rows, header="match_id,reason,evidence"):
    p = tmp_path / "acks.csv"
    p.write_text("# reviewed rows only\n" + header + "\n" + "".join(r + "\n" for r in rows), encoding="utf-8")
    return p


def _check_committed_ack_list(path):
    """What CI holds the committed list to: the daily run can load it, and it keeps its comment block. It may hold
    rows: OPERATIONS.md ("The ack list") has a person commit them, and deploy needs this suite green."""
    acks = msc.load_acks(path)  # AckListError on anything the daily run would refuse (exit 1, every day)
    assert any(ln.startswith("#") for ln in path.read_text(encoding="utf-8-sig").splitlines())
    return acks


def test_the_committed_ack_list_is_one_the_daily_run_accepts():
    path = SCRIPTS_DIR / "data" / "mma_stale_bout_acks.csv"
    assert path == msc.ACK_LIST_PATH
    _check_committed_ack_list(path)


def test_the_committed_ack_list_may_hold_reviewed_rows(tmp_path):
    # The first ack a person commits must not turn CI red: the same check, on the committed file plus one row.
    p = tmp_path / "acks.csv"
    committed = msc.ACK_LIST_PATH.read_text(encoding="utf-8-sig").rstrip("\n")
    p.write_text(f"{committed}\n{HOME},cancel_unproven,ESPN lists it STATUS_CANCELED; reviewed\n", encoding="utf-8")
    assert _check_committed_ack_list(p)[HOME].reason == "cancel_unproven"


def test_load_acks_reads_reviewed_rows(tmp_path):
    p = _acks(tmp_path, f'{ROW},cancel_unproven,"ESPN lists it STATUS_CANCELED on the 11-07 card, reviewed 11-28"')
    assert msc.load_acks(p) == {
        ROW: msc.Ack(ROW, "cancel_unproven", "ESPN lists it STATUS_CANCELED on the 11-07 card, reviewed 11-28")
    }


@pytest.mark.parametrize(
    "rows, header, why",
    [
        ([f"{ROW},cancel_unproven,seen"], "match_id,reason", "missing column(s) evidence"),
        ([f"{ROW},cancel_unproven,"], None, "empty evidence"),
        ([f"{ROW},,seen"], None, "empty reason"),
        (["not-a-uuid,cancel_unproven,seen"], None, "is not a UUID"),
        ([f"{ROW},cancel_unproven,seen", f"{ROW},redrawn_unproven,seen"], None, "listed twice"),
        ([f"{ROW},open_rec,seen"], None, "open_rec is never acked"),
        ([f"{ROW},cancel_unprovn,seen"], None, "is not an anomaly reason"),
        ([f"{ROW},rec_home,seen"], None, "is not an anomaly reason"),
        ([f"{ROW},ack_mismatch,seen"], None, "is not an anomaly reason"),  # made by plan_rows, never listed
    ],
)
def test_a_malformed_ack_list_is_refused(tmp_path, rows, header, why):
    p = _acks(tmp_path, *rows, header=header or "match_id,reason,evidence")
    with pytest.raises(msc.AckListError, match=re.escape(why)):
        msc.load_acks(p)


def test_a_missing_ack_list_is_an_error_not_an_empty_list(tmp_path):
    with pytest.raises(OSError):
        msc.load_acks(tmp_path / "nope.csv")


ACK_ROW = f"{ROW},cancel_unproven,Adrian Yañez v Mantas Kondratavičius: ESPN lists it STATUS_CANCELED; reviewed\n"


def test_an_ack_list_saved_with_a_byte_order_mark_loads(tmp_path):
    # a spreadsheet's "CSV UTF-8" starts the file with a BOM: it must not hide the first '#', or the header
    p = tmp_path / "acks.csv"
    p.write_bytes(("# reviewed rows only\nmatch_id,reason,evidence\n" + ACK_ROW).encode("utf-8-sig"))
    assert p.read_bytes().startswith(b"\xef\xbb\xbf#")
    (ack,) = msc.load_acks(p).values()
    assert (ack.match_id, ack.reason) == (ROW, "cancel_unproven") and "Yañez" in ack.evidence
    p.write_bytes(("match_id,reason,evidence\n" + ACK_ROW).encode("utf-8-sig"))  # no comment line: the header first
    assert list(msc.load_acks(p)) == [ROW]


@pytest.mark.parametrize(
    "content, why",
    [
        # a spreadsheet's default export on Windows: 'ñ' is the single byte 0xF1, not UTF-8
        (("match_id,reason,evidence\n" + ACK_ROW).encode("cp1252", errors="replace"), "UnicodeDecodeError"),
        (("# Yañez\nmatch_id,reason,evidence\n").encode("latin-1"), "UnicodeDecodeError"),
        # one field over the csv module's limit (an unclosed quote swallowing the rest of a file does this)
        (f'match_id,reason,evidence\n{ROW},cancel_unproven,"{"x" * 140_000}\n'.encode(), "Error: field larger than"),
    ],
    ids=["cp1252", "latin-1 comment", "csv field limit"],
)
def test_an_ack_list_that_is_not_utf8_csv_is_refused_as_a_malformed_list(tmp_path, content, why):
    p = tmp_path / "acks.csv"
    p.write_bytes(content)
    with pytest.raises(msc.AckListError, match="not a UTF-8 CSV file") as caught:
        msc.load_acks(p)
    assert why in str(caught.value) and str(p) in str(caught.value)


@pytest.mark.parametrize(
    "rows",
    [
        [f'{ROW},cancel_unproven,"ESPN card checked', f'{HOME},dropped_from_card,"reversed by hand, keep"'],
        [f'{ROW},cancel_unproven,"ESPN card checked', f"{HOME},dropped_from_card,reversed by hand"],
        [f'{ROW},cancel_unproven,"ESPN card checked', f'{HOME},dropped_from_card,"'],
        [f'{ROW},cancel_unproven,"ESPN card checked"x', f"{HOME},dropped_from_card,reversed by hand"],
        [f'{ROW},cancel_unproven,checked,"a comma outside quotes', f'{HOME},dropped_from_card,"'],
    ],
    ids=[
        "closed by the next row's quote",
        "open to the end of the file",
        "closed at a row end",
        "text after a quote",
        "in a column past the last",
    ],
)
def test_an_unclosed_quote_never_swallows_the_next_listed_row(tmp_path, rows):
    # Read leniently, the next row becomes part of this row's evidence: a row listed to be kept is then not listed at
    # all, and the next apply deletes it.
    p = _acks(tmp_path, *rows)
    with pytest.raises(msc.AckListError, match="one row per line"):
        msc.load_acks(p)


def test_a_quote_inside_the_evidence_still_loads(tmp_path):
    quoted = f'{ROW},cancel_unproven,"ESPN says ""Canceled"", reviewed"'
    p = _acks(tmp_path, quoted, f'{HOME},dropped_from_card,a "b" c')
    assert [a.evidence for a in msc.load_acks(p).values()] == ['ESPN says "Canceled", reviewed', 'a "b" c']


def test_a_person_can_hold_a_write_through_the_ack_list_under_the_reason_the_row_line_prints(tmp_path):
    p = _acks(tmp_path, f"{ROW},dropped_from_card,the 11-29 delete was reversed by hand: keep the row")
    acks = msc.load_acks(p)
    assert acks == {ROW: msc.Ack(ROW, "dropped_from_card", "the 11-29 delete was reversed by hand: keep the row")}
    (held,) = msc.plan_rows([facts()], acks)
    assert held.classified == msc.Decision("DELETE", "dropped_from_card")
    assert held.decision == msc.Decision("KEEP", "acked") and msc.writes_of([held]) == []
    assert msc.row_line(held).endswith("cancelled -> KEEP acked (dropped_from_card)")
    assert msc.summarize([held]) == {"delete": 0, "retire": 0, "keep": 0, "acked": 1, "wait": 0, "anomaly": 0}
    assert msc.stale_acks([held], acks) == [] and msc.check_caps([held], 0, 0, 0) == []

    retire = {ROW: msc.Ack(ROW, "pinned_duplicate", "un-retired by hand on 11-29; reviewed")}
    (held,) = msc.plan_rows([fork()], retire)
    assert held.classified == msc.Decision("RETIRE", "pinned_duplicate", TWIN)
    assert held.decision == msc.Decision("KEEP", "acked", TWIN) and msc.apply_soak([held], T0) == [held]

    # the hold is for the write it names, and for nothing else: listed under another reason, the row is still never
    # written (held as ANOMALY ack_mismatch until the entry is corrected or removed)
    (other,) = msc.plan_rows([fork()], acks)  # listed as a delete, planned as a retire
    assert other.decision == msc.Decision("ANOMALY", "ack_mismatch", TWIN) and msc.writes_of([other]) == []
    assert "now classifies RETIRE pinned_duplicate" in msc.stale_acks([other], acks)[0]
    (kept,) = msc.plan_rows([facts(recs_by_match=("void",))], acks)
    assert kept.decision == msc.Decision("KEEP", "rec_home") and len(msc.stale_acks([kept], acks)) == 1
    assert msc.HOLDABLE_WRITES == {"dropped_from_card": "DELETE", "pinned_duplicate": "RETIRE"}


def test_an_ack_holds_only_the_anomaly_it_names():
    redrawn = facts(metadata={"redrawn_espn_id": "401928114"})
    ack = {ROW: msc.Ack(ROW, "redrawn_unproven", "reviewed")}
    (p,) = msc.plan_rows([redrawn], ack)
    assert p.decision == msc.Decision("KEEP", "acked") and p.classified.reason == "redrawn_unproven"
    assert msc.summarize([p]) == {"delete": 0, "retire": 0, "keep": 0, "acked": 1, "wait": 0, "anomaly": 0}
    assert msc.stale_acks([p], ack) == []
    # the same id, another class: reported again, and the ack is called stale; a listed row this run would write is
    # never written: held as ANOMALY ack_mismatch
    for other in (facts(metadata={}), facts(), fork(), facts(recs_by_match=("void",))):
        (q,) = msc.plan_rows([other], ack)
        assert q.classified == msc.classify(other)
        if q.classified.action in msc.WRITE_ACTIONS:
            assert q.decision == msc.Decision("ANOMALY", "ack_mismatch", q.classified.twin_id)
        else:
            assert q.decision == q.classified
        (sentence,) = msc.stale_acks([q], ack)
        assert ROW in sentence and "redrawn_unproven" in sentence and q.classified.reason in sentence


def test_an_open_rec_is_never_acked_whatever_the_list_says():
    row = facts(recs_by_match=("pending",))
    (p,) = msc.plan_rows([row], {ROW: msc.Ack(ROW, "open_rec", "typed past load_acks")})
    assert p.decision == msc.Decision("ANOMALY", "open_rec")


@pytest.mark.parametrize("listed", ["pinned_duplicate", "cancel_unproven", "redrawn_unproven", "no_updated_at"])
def test_a_listed_row_is_never_written_whatever_reason_it_is_listed_under(listed):
    acks = {ROW: msc.Ack(ROW, listed, "restored from the archive on 11-29: keep; reviewed")}
    (p,) = msc.plan_rows([facts()], acks)
    assert p.classified == msc.Decision("DELETE", "dropped_from_card")
    assert p.decision == msc.Decision("ANOMALY", "ack_mismatch") and msc.writes_of([p]) == []
    assert msc.summarize([p])["anomaly"] == 1 and msc.check_caps([p], 0, 0, 0) == []
    sentence = msc.remedy(p)
    assert "DELETE (dropped_from_card)" in sentence
    assert "correct its reason in the ack list to dropped_from_card" in sentence
    assert msc.row_line(p).endswith("cancelled -> ANOMALY ack_mismatch")
    assert len(msc.stale_acks([p], acks)) == 1  # and the WARNING still names the listed reason
    # everything else that reads a decision takes the new reason: the soak, the drift signature, the log, the page
    assert msc.apply_soak([p], T0) == [p] and msc.write_signature([p]) == {}
    msc.log_plan([p])
    page = msc.page_text(3, True, "", [p], T0 + timedelta(days=10), 96)
    assert "PLAN delete=0 retire=0 keep=0 acked=0 wait=0 anomaly=1" in page
    assert f"ack_mismatch, held 6 days: {sentence}" in page and "<" not in sentence

    retire = {ROW: msc.Ack(ROW, "dropped_from_card", "un-retired by hand on 11-29; reviewed")}
    (q,) = msc.plan_rows([fork()], retire)
    assert q.classified == msc.Decision("RETIRE", "pinned_duplicate", TWIN)
    assert q.decision == msc.Decision("ANOMALY", "ack_mismatch", TWIN) and msc.writes_of([q]) == []
    assert "correct its reason in the ack list to pinned_duplicate" in msc.remedy(q)
    # the mismatch is the list's own doing: it is not a reason a row can be listed under
    assert "ack_mismatch" not in msc.REMEDIES and "ack_mismatch" not in msc.HOLDABLE_WRITES


def test_an_ack_for_a_row_that_is_gone_is_stale():
    ack = {ROW: msc.Ack(ROW, "cancel_unproven", "reviewed")}
    assert msc.stale_acks([], ack) == [f"{ROW} (cancel_unproven) is no longer a stale MMA row"]


# --- the backup soak ------------------------------------------------------------------------------------------------


def test_a_write_waits_until_a_dump_holds_the_row():
    stamp = T0 + timedelta(days=1)
    older, at, newer, unknown = (
        facts(id=f"0000000{i}-0000-4000-8000-000000000000", updated_at=u)
        for i, u in enumerate((stamp - timedelta(seconds=1), stamp, stamp + timedelta(hours=1), None))
    )
    plan = msc.plan_rows([older, at, newer], {})
    assert [p.decision.action for p in plan] == ["DELETE"] * 3
    # classify() never plans a write for a row without updated_at (it would wait here for ever, at INFO: the
    # anomaly says so instead); the soak still holds one handed to it, whoever built that plan
    assert msc.classify(unknown) == msc.Decision("ANOMALY", "no_updated_at")
    delete = msc.Decision("DELETE", "dropped_from_card")
    plan.append(msc.Planned(unknown, delete, delete))
    soaked = msc.apply_soak(plan, stamp)
    assert [(p.decision.action, p.decision.reason) for p in soaked] == [
        ("DELETE", "dropped_from_card"),
        ("WAIT", "backup_soak"),
        ("WAIT", "backup_soak"),
        ("WAIT", "backup_soak"),
    ]
    assert msc.summarize(soaked) == {"delete": 1, "retire": 0, "keep": 0, "acked": 0, "wait": 3, "anomaly": 0}


def test_the_soak_holds_a_retire_and_touches_nothing_else():
    stamp = T0
    rows = [fork(), facts(recs_by_match=("void",)), facts(metadata={})]  # all updated after the stamp
    soaked = msc.apply_soak(msc.plan_rows(rows, {}), stamp)
    assert [(p.decision.action, p.decision.reason, p.decision.twin_id) for p in soaked] == [
        ("WAIT", "backup_soak", TWIN),
        ("KEEP", "rec_home", None),
        ("ANOMALY", "cancel_unproven", None),
    ]


# --- the caps -------------------------------------------------------------------------------------------------------


def _dropped(n, card):
    return [
        facts(id=f"{card:04d}{i:04d}-0000-4000-8000-000000000000", metadata={**PROOF, "dropped_from_event": str(card)})
        for i in range(n)
    ]


def test_caps():
    caps = dict(max_deletes_per_card=6, max_deletes=20, max_retires=8)
    backlog = msc.plan_rows(_dropped(6, 1) + _dropped(6, 2) + _dropped(6, 3), {})
    assert msc.check_caps(backlog, **caps) == []  # a backlog over several cards is not a blow-up
    emptied = msc.plan_rows(_dropped(7, 1) + _dropped(2, 2), {})
    assert msc.check_caps(emptied, **caps) == ["7 deletes on card 1 is over --max-deletes-per-card 6"]
    many = msc.plan_rows([f for card in range(1, 5) for f in _dropped(6, card)], {})
    assert msc.check_caps(many, **{**caps, "max_deletes": 23}) == ["24 deletes is over --max-deletes 23"]
    forks = msc.plan_rows([fork(id=f"0000000{i}-0000-4000-8000-000000000000") for i in range(3)], {})
    assert msc.check_caps(forks, **{**caps, "max_retires": 2}) == ["3 retires is over --max-retires 2"]
    assert msc.check_caps(forks, **{**caps, "max_retires": 3}) == []
    both = msc.check_caps(emptied + forks, max_deletes_per_card=6, max_deletes=8, max_retires=0)
    assert len(both) == 3  # every cap that is over is named


def test_deletes_without_a_card_id_count_as_one_card():
    rows = [
        facts(id=f"0000000{i}-0000-4000-8000-000000000000", metadata={**PROOF, "dropped_from_event": None})
        for i in range(3)
    ]
    plan = msc.plan_rows(rows, {})
    assert msc.check_caps(plan, 2, 20, 8) == ["3 deletes on card no card id is over --max-deletes-per-card 2"]


def test_held_rows_never_count_towards_a_cap():
    plan = msc.plan_rows([facts(metadata={}), facts(recs_by_match=("void",))], {})
    assert msc.check_caps(plan, 0, 0, 0) == []
    waiting = msc.apply_soak(msc.plan_rows(_dropped(7, 1), {}), T0)
    assert msc.check_caps(waiting, 6, 20, 8) == []


def test_a_held_write_leaves_the_caps_count_and_every_text_about_the_list_says_so():
    held, *rest = _dropped(7, 1)
    acks = {held.id: msc.Ack(held.id, "dropped_from_card", "reviewed: keep")}
    caps = dict(max_deletes_per_card=6, max_deletes=20, max_retires=8)
    assert msc.check_caps(msc.plan_rows([held, *rest], {}), **caps) == [
        "7 deletes on card 1 is over --max-deletes-per-card 6"
    ]
    plan = msc.plan_rows([held, *rest], acks)  # one row held: the plan is within the cap, the other six are written
    assert msc.check_caps(plan, **caps) == [] and len(msc.writes_of(plan, "DELETE")) == 6
    # held under another reason (ANOMALY ack_mismatch): out of the count just the same
    wrong = msc.plan_rows([held, *rest], {held.id: msc.Ack(held.id, "cancel_unproven", "reviewed: keep")})
    assert msc.check_caps(wrong, **caps) == [] and len(msc.writes_of(wrong, "DELETE")) == 6
    # so no text may say the list cannot cause a write; each says what a hold does to the caps instead
    texts = {
        "plan_rows.__doc__": msc.plan_rows.__doc__,
        "the ack list's header": msc.ACK_LIST_PATH.read_text(encoding="utf-8"),
        "OPERATIONS.md": (REPO / "OPERATIONS.md").read_text(encoding="utf-8"),
    }
    for where, text in texts.items():
        flat = " ".join(text.split())
        assert "never cause a write" not in flat and "nothing in it causes a write" not in flat, where
        assert "does not count toward" in flat, where


# --- exit codes and the plan line -----------------------------------------------------------------------------------


def test_the_runbook_names_the_exit_1_that_leaves_the_writes_committed():
    # the behaviour: tests/unit/test_mma_stale_bout_cleanup_pg.py::
    # test_a_committed_run_whose_archive_cannot_be_renamed_names_the_file_that_is_the_record
    text = (REPO / "OPERATIONS.md").read_text(encoding="utf-8")
    assert "committed, but the archive could not be renamed" in text
    assert "Everything was rolled back. |" not in text


def test_exit_code_precedence_is_1_then_2_then_4_then_3():
    assert (msc.EXIT_OK, msc.EXIT_ERROR, msc.EXIT_REFUSED, msc.EXIT_ANOMALY, msc.EXIT_BACKUP) == (0, 1, 2, 3, 4)
    for error in (False, True):
        for over_cap in (False, True):
            for backup_failed in (False, True):
                for anomalies in (False, True):
                    want = 1 if error else 2 if over_cap else 4 if backup_failed else 3 if anomalies else 0
                    assert msc.exit_code(error, over_cap, backup_failed, anomalies) == want
    assert msc.exit_code() == 0


def test_plan_line_has_a_fixed_shape():
    plan = msc.plan_rows([facts(), fork(), facts(recs_by_match=("void",)), facts(metadata={})], {})
    assert msc.plan_line(msc.summarize(plan)) == "PLAN delete=1 retire=1 keep=1 acked=0 wait=0 anomaly=1"
    assert msc.plan_line(msc.summarize([])) == "PLAN delete=0 retire=0 keep=0 acked=0 wait=0 anomaly=0"


def test_row_lines():
    ack = {ROW: msc.Ack(ROW, "cancel_unproven", "seen")}
    (d, r) = msc.plan_rows([facts(), fork()], {})
    (a,) = msc.plan_rows([facts(metadata={})], ack)
    assert (
        msc.row_line(d)
        == f"ROW {ROW} Gabriel Lorenço v Alvin Hines 2026-11-07T22:00Z cancelled -> DELETE dropped_from_card"
    )
    assert msc.row_line(r).endswith(f"scheduled -> RETIRE pinned_duplicate twin={TWIN}")
    assert msc.row_line(a).endswith("cancelled -> KEEP acked (cancel_unproven)")
    (m,) = msc.plan_rows([facts()], ack)  # the same delete, listed under another reason: never written
    assert msc.row_line(m).endswith("cancelled -> ANOMALY ack_mismatch")


def test_anomalies_are_logged_at_error_with_their_remedy_and_prices_left_behind_at_warning(caplog):
    lone = fork(odds=14, snapshots=181, twins=(twin(odds=0, snapshots=0),))
    shared = fork(id=OTHER, odds=6, snapshots=11, twins=(twin(odds=14, snapshots=230),))
    with caplog.at_level(logging.INFO, logger="mma_stale_bout_cleanup"):
        msc.log_plan(msc.plan_rows([lone, shared, facts(metadata={}), facts(id=HOME)], {}))
    by_level = {(r.levelname, r.getMessage()) for r in caplog.records}
    errors = [m for lvl, m in by_level if lvl == "ERROR"]
    assert len(errors) == 1 and "ANOMALY cancel_unproven — " + msc.REMEDIES["cancel_unproven"] in errors[0]
    warnings = [m for lvl, m in by_level if lvl == "WARNING"]
    assert len(warnings) == 1 and f"ROW {ROW} prices_only_on_duplicate odds=14 snapshots=181" in warnings[0]
    assert ("INFO", "PLAN delete=1 retire=2 keep=0 acked=0 wait=0 anomaly=1") in by_level


# --- the write statements against the classification ----------------------------------------------------------------

# Why a row that fails each guard is never a planned write. "selection": the candidate query does not read such a
# row at all; "observed": the guard compares with the plan's own value, so failing it is drift, and the value is
# in the write signature the lock re-check compares; otherwise the facts of a row failing it, which classify()
# must hold. A new guard needs an entry here, or this test fails.
SELECTION = "selection"
OBSERVED = "observed"
DELETE_GUARD_FAILS = {
    "sport": SELECTION,
    "floor": SELECTION,
    "match_date": OBSERVED,
    "home": OBSERVED,
    "away": OBSERVED,
    "updated_at": OBSERVED,
    "status": facts(status="scheduled"),
    "proof_source": facts(metadata={**PROOF, "status_source": "operator"}),
    "proof_status": facts(metadata={**PROOF, "espn_status": "STATUS_CANCELED"}),
    "no_orphan_label": facts(metadata={**PROOF, **ORPHAN}, orphan_target=INTACT),
    "no_espn_id": facts(espn_id="401933235"),
    "no_rec_by_match": facts(recs_by_match=("void",)),
    "no_history_by_match": facts(history_by_match=1),
    "no_rec_via_prediction": facts(recs_via_prediction=(via(),)),
}
RETIRE_GUARD_FAILS = {
    "sport": SELECTION,
    "floor": SELECTION,
    "status": OBSERVED,
    "match_date": OBSERVED,
    "home": OBSERVED,
    "away": OBSERVED,
    "updated_at": OBSERVED,
    "twin_kickoff": OBSERVED,
    "status_allowed": fork(status="postponed"),
    "no_orphan_label": fork(metadata=dict(ORPHAN), orphan_target=INTACT),
    "no_espn_id": fork(espn_id="401933235"),
    "no_rec_by_match": fork(recs_by_match=("void",)),
    "no_history_by_match": fork(history_by_match=1),
    "pinned": fork(recs_via_prediction=()),
    "no_open_rec": fork(recs_via_prediction=(via("pending"),)),
    "recs_on_twin": fork(recs_via_prediction=(via(match_id=OTHER),)),
    "twin_finished": fork(twins=()),  # a twin that is not finished is not among the facts
    "twin_pair": fork(twins=()),  # nor is a row for another pairing
    "twin_window": fork(twins=()),  # nor a finished row outside the twin window
}
SIGNATURE_FIELDS = {
    "match_date": dict(match_date=T0 + timedelta(minutes=1)),
    "home": dict(home_team_id=OTHER),
    "away": dict(away_team_id=OTHER),
    "updated_at": dict(updated_at=T0),
    "status": dict(status="cancelled"),
    "twin_kickoff": dict(twins=(twin(2.5),)),
}


@pytest.mark.parametrize(
    "guards, fails, base, action",
    [
        (msc.DELETE_GUARDS, DELETE_GUARD_FAILS, facts(), "DELETE"),
        (msc.RETIRE_GUARDS, RETIRE_GUARD_FAILS, fork(), "RETIRE"),
    ],
    ids=["delete", "retire"],
)
def test_a_row_failing_any_write_guard_is_never_a_planned_write(guards, fails, base, action):
    assert msc.classify(base).action == action
    assert {name for name, _sql in guards} == set(fails)
    (planned,) = msc.plan_rows([base], {})
    for name, why in fails.items():
        if why == SELECTION:
            continue
        if why == OBSERVED:
            (changed,) = msc.plan_rows([replace(base, **SIGNATURE_FIELDS[name])], {})
            assert changed.decision.action == action, name  # still the same write
            assert msc.write_signature([changed]) != msc.write_signature([planned]), name  # so the re-check sees it
            continue
        assert msc.classify(why).action in ("KEEP", "ANOMALY"), name


def test_the_selection_guards_are_the_candidate_querys_own_predicates():
    assert "l.sport = 'mma'" in msc.CANDIDATES_SQL and "l.sport = 'mma'" in dict(msc.DELETE_GUARDS)["sport"]
    floor = "m.match_date < %(as_of)s::timestamptz - (%(stale)s || ' hours')::interval"
    assert floor in msc.CANDIDATES_SQL and dict(msc.DELETE_GUARDS)["floor"] == floor == dict(msc.RETIRE_GUARDS)["floor"]
    # NULL-safe: a row with no status (the CHECK lets NULL through) is read and reported, not skipped
    assert "m.status IS DISTINCT FROM 'finished'" in msc.CANDIDATES_SQL and "<>" not in msc.CANDIDATES_SQL
    assert "now()" not in msc.CANDIDATES_SQL.lower()  # staleness is measured from as_of, in every statement
    window = "(%(window)s || ' hours')::interval"  # the twin window, in the facts and in the RETIRE's own guard
    assert f"t.match_date >= c.match_date - {window}" in msc.TWINS_SQL
    assert f"t.match_date <= c.match_date + {window}" in msc.TWINS_SQL
    assert (
        f"t.match_date >= m.match_date - {window} AND t.match_date <= m.match_date + {window}"
        in dict(msc.RETIRE_GUARDS)["twin_window"]
    )


def test_the_facts_that_hold_a_row_are_null_safe():
    # status and the two fighter ids of a matches row are nullable. `<>` and `NOT (a AND b)` are NULL for such a
    # row, which a WHERE reads as false: the row that should HOLD a candidate would vanish from its facts.
    for statement in (msc.PAIR_ROWS_SQL, msc.OTHER_BOUTS_SQL):
        assert "o.status IS DISTINCT FROM 'cancelled'" in statement and "<> 'cancelled'" not in statement
    assert "AND NOT COALESCE(o.home_team_id IN (c.home_team_id, c.away_team_id)" in msc.OTHER_BOUTS_SQL
    assert "LEFT JOIN teams opp" in msc.OTHER_BOUTS_SQL  # an opponent with no fighter row comes back as NULL


def test_the_guards_of_each_statement_by_name_and_only_matches_is_ever_written():
    # A literal list: adding or dropping a guard is a deliberate edit here, in the *_GUARD_FAILS tables above and
    # in the per-guard Postgres cases (which are what show each guard works; the statements are BUILT from these
    # tuples, so asserting that the text contains them would prove nothing).
    assert [name for name, _sql in msc.DELETE_GUARDS] == [
        "sport",
        "status",
        "proof_source",
        "proof_status",
        "no_orphan_label",
        "no_espn_id",
        "match_date",
        "home",
        "away",
        "updated_at",
        "floor",
        "no_rec_by_match",
        "no_history_by_match",
        "no_rec_via_prediction",
    ]
    assert [name for name, _sql in msc.RETIRE_GUARDS] == [
        "sport",
        "status",
        "status_allowed",
        "match_date",
        "home",
        "away",
        "updated_at",
        "floor",
        "no_orphan_label",
        "no_espn_id",
        "no_rec_by_match",
        "no_history_by_match",
        "pinned",
        "no_open_rec",
        "recs_on_twin",
        "twin_finished",
        "twin_kickoff",
        "twin_pair",
        "twin_window",
    ]
    assert msc.DELETE_SQL == msc.delete_sql() and msc.RETIRE_SQL == msc.retire_sql()
    assert msc.DELETE_SQL.count("\n       AND ") == 14 and msc.RETIRE_SQL.count("\n       AND ") == 19
    assert msc.DELETE_SQL.strip().startswith("DELETE FROM matches m") and "RETURNING m.id" in msc.DELETE_SQL
    assert msc.RETIRE_SQL.strip().startswith("UPDATE matches m") and "RETURNING m.id" in msc.RETIRE_SQL
    statements = [v for k, v in vars(msc).items() if k.endswith("_SQL") and isinstance(v, str)]
    writers = [s for s in statements if s.strip().split()[0] in ("INSERT", "UPDATE", "DELETE")]
    assert sorted(writers) == sorted([msc.DELETE_SQL, msc.RETIRE_SQL])
    source = (SCRIPTS_DIR / "mma_stale_bout_cleanup.py").read_text(encoding="utf-8")
    for forbidden in ("UPDATE betting_recommendations", "UPDATE predictions", "DELETE FROM teams", "INSERT INTO"):
        assert forbidden not in source, forbidden  # no rec is rewritten, no prediction moved, no fighter row touched


def test_the_lock_takes_the_planned_rows_by_id_without_a_join():
    assert msc.LOCK_ROWS_SQL == "SELECT id::text AS id FROM matches WHERE id = ANY(%s::uuid[]) ORDER BY id FOR UPDATE"
    assert "JOIN" not in msc.LOCK_TWINS_SQL and msc.LOCK_TWINS_SQL.endswith("ORDER BY id FOR SHARE")
    assert (msc.LOCK_TIMEOUT, msc.STATEMENT_TIMEOUT) == ("10s", "60s")


def test_retire_params_carry_the_label_and_the_observed_values():
    (p,) = msc.plan_rows([fork()], {})
    as_of = datetime(2026, 11, 28, 7, 40, tzinfo=timezone.utc)
    params = msc.retire_params(p, as_of, 96)
    assert params["twin"] == TWIN and params["twin_match_date"] == T0 + timedelta(hours=2)
    assert params["note"] == "mma_stale_bout_cleanup 2026-11-28: duplicate of the finished bout"
    assert (params["status"], params["match_date"], params["home"], params["away"]) == ("scheduled", T0, HOME, AWAY)
    assert params["updated_at"] == p.facts.updated_at and (params["as_of"], params["stale"]) == (as_of, "96")
    assert params["window"] == "72" and msc.retire_params(p, as_of, 96, 24)["window"] == "24"  # the run's own window
    assert set(re.findall(r"%\((\w+)\)s", msc.RETIRE_SQL)) == set(params)  # every placeholder, and nothing spare
    gone = replace(p, decision=msc.Decision("RETIRE", "pinned_duplicate", OTHER))
    with pytest.raises(msc.GuardError, match="which the facts do not hold"):
        msc.retire_params(gone, as_of, 96)


# --- what a delete reaches ------------------------------------------------------------------------------------------


def _fk(name, child, parent, on_delete="c", col="match_id", pcol="id"):
    return msc.ForeignKey(name, ("public", child), ("public", parent), on_delete, (col,), (pcol,))


def test_delete_reach_walks_the_catalog_down_from_matches():
    fks = [
        _fk("predictions_match", "predictions", "matches"),
        _fk("odds_match", "odds", "matches"),
        _fk("rec_match", "betting_recommendations", "matches", "a"),
        _fk("history_match", "betting_history", "matches", "n"),
        _fk("rec_prediction", "betting_recommendations", "predictions", "a", "prediction_id"),
        _fk("notes_prediction", "prediction_notes", "predictions", "c", "prediction_id"),
        _fk("legs_rec", "accumulator_legs", "betting_recommendations", "c", "recommendation_id"),  # below a blocker
        _fk("matches_league", "matches", "leagues", "c", "league_id"),  # above matches: not walked
        _fk("players_team", "players", "teams", "n", "team_id"),
    ]
    reach = msc.delete_reach(fks)
    assert [msc.path_label(p) for p in reach.cascades] == [
        "odds.match_id",
        "predictions.match_id",
        "predictions.match_id > prediction_notes.prediction_id",
    ]
    assert sorted(msc.path_label(p) for p in reach.blockers) == [
        "betting_history.match_id",
        "betting_recommendations.match_id",
        "predictions.match_id > betting_recommendations.prediction_id",
    ]
    assert reach.unsupported == ()


def test_a_cascade_that_loops_is_a_catalog_the_tool_refuses():
    fks = [
        _fk("threads_match", "threads", "matches"),
        _fk("threads_parent", "threads", "threads", "c", "parent_id"),
    ]
    reach = msc.delete_reach(fks)
    assert [msc.path_label(p) for p in reach.cascades] == ["threads.match_id"]
    assert len(reach.unsupported) == 1 and "threads_parent" in reach.unsupported[0]
    back = msc.delete_reach([_fk("m_self", "matches", "matches", "c", "replay_of")])
    assert back.cascades == () and "m_self" in back.unsupported[0]


def test_check_gates_names_each_part_of_the_after_state_that_moved():
    before = dict(recs_md5="a", history=2, history_without_match=0, mma_finished=10, mma_matches=30)
    msc.check_gates(before, {**before, "mma_matches": 28}, 2)
    for change, why in [
        ({"recs_md5": "b"}, "a betting_recommendations row changed"),
        ({"history": 1}, "betting_history went 2 -> 1 rows"),
        ({"history_without_match": 1}, "without a match went 0 -> 1"),
        ({"mma_finished": 9}, "finished MMA bouts went 10 -> 9"),
        ({"mma_matches": 27}, "MMA bouts fell by 3, the plan deletes 2"),
        ({"mma_matches": 30}, "MMA bouts fell by 0, the plan deletes 2"),
    ]:
        with pytest.raises(msc.GuardError, match=why):
            msc.check_gates(before, {**before, "mma_matches": 28, **change}, 2)


# --- the archive file -----------------------------------------------------------------------------------------------


def test_the_archive_is_named_by_stamp_and_pid_and_starts_pending():
    when = datetime(2026, 11, 28, 7, 40, 3, 123456, tzinfo=timezone.utc)
    path = msc.archive_path(Path("/app/backups"), when)
    assert path == Path(f"/app/backups/mma_stale_bout_cleanup_20261128T074003123456Z_{os.getpid()}.jsonl.gz.pending")
    archive = msc.ArchiveFile(path)
    assert archive.final.name == path.name.removesuffix(".pending") and archive.final.name.endswith(".jsonl.gz")
    assert archive.rolledback.name == archive.final.name + ".rolledback"


def test_the_archive_file_is_exclusive_and_only_ever_renames_what_it_created(tmp_path):
    archive = msc.ArchiveFile(tmp_path / "run.jsonl.gz.pending")
    assert archive.rollback() is None and list(tmp_path.iterdir()) == []  # nothing written: nothing to rename
    archive.write(['{"table": "matches"}', '{"table": "odds"}'])
    assert archive.created and archive.rows == 2 and [p.name for p in tmp_path.iterdir()] == ["run.jsonl.gz.pending"]
    with gzip.open(archive.pending, "rt", encoding="utf-8") as fh:
        assert fh.read() == '{"table": "matches"}\n{"table": "odds"}\n'

    second = msc.ArchiveFile(archive.pending)  # another run that drew the same name
    with pytest.raises(FileExistsError):
        second.write(["x"])
    assert not second.created and second.rollback() is None and archive.pending.exists()  # the first file is intact

    assert archive.commit() == tmp_path / "run.jsonl.gz" and [p.name for p in tmp_path.iterdir()] == ["run.jsonl.gz"]
    other = msc.ArchiveFile(tmp_path / "other.jsonl.gz.pending")
    other.write(["y"])
    assert other.rollback() == tmp_path / "other.jsonl.gz.rolledback"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["other.jsonl.gz.rolledback", "run.jsonl.gz"]


# --- arguments ------------------------------------------------------------------------------------------------------


def test_argument_defaults(monkeypatch):
    monkeypatch.delenv("BACKUP_LOCAL_DIR", raising=False)
    args = msc.parse_args(["--database-url", "postgresql://x/y"])
    opts = msc.options_from(args)
    assert opts == msc.Options() and not opts.apply
    assert (opts.stale_after_hours, opts.twin_window_hours) == (96, 72)
    assert (opts.max_deletes_per_card, opts.max_deletes, opts.max_retires) == (6, 20, 8)
    assert opts.backup_dir == Path("/app/backups") and opts.max_backup_age_hours == 30
    assert args.ack_list == SCRIPTS_DIR / "data" / "mma_stale_bout_acks.csv"
    assert (msc.PAIR_WINDOW_HOURS, msc.OTHER_BOUT_WINDOW_HOURS) == (72, 24)
    assert msc.BACKUP_CHECK_DEADLINE_SECONDS < 300 / 2  # well under the DAG's kill


def test_arguments_from_the_environment(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://env/db")
    monkeypatch.setenv("BACKUP_LOCAL_DIR", "/srv/dumps")
    args = msc.parse_args(["--apply", "--as-of", "2026-11-01T07:40:00Z", "--max-deletes", "9"])
    opts = msc.options_from(args)
    assert args.database_url == "postgresql://env/db" and opts.apply and opts.backup_dir == Path("/srv/dumps")
    assert opts.as_of == datetime(2026, 11, 1, 7, 40, tzinfo=timezone.utc) and opts.max_deletes == 9


@pytest.mark.parametrize(
    "argv, why",
    [
        (["--stale-after-hours", "95"], "--stale-after-hours must be >= 96"),
        (["--stale-after-hours", "-96"], "--stale-after-hours must be >= 96"),
        (["--stale-after-hours", "four"], "invalid int value"),
        (["--twin-window-hours", "0"], "--twin-window-hours must be in"),
        (["--twin-window-hours", "169"], "--twin-window-hours must be in"),
        (["--as-of", "2999-01-01T00:00:00Z"], "is in the future"),
        (["--as-of", "2026-11-01T07:40:00"], "has no time zone"),
        (["--as-of", "yesterday"], "is not an ISO-8601 timestamp"),
        (["--max-deletes", "-1"], "--max-deletes must be >= 0"),
        (["--max-deletes-per-card", "-1"], "--max-deletes-per-card must be >= 0"),
        (["--max-retires", "-1"], "--max-retires must be >= 0"),
        (["--max-backup-age-hours", "0"], "--max-backup-age-hours must be > 0"),
        (["--skip-backup-check"], "unrecognized arguments"),
        (["--aply"], "unrecognized arguments"),
    ],
)
def test_an_unusable_request_is_refused(argv, why):
    with pytest.raises(msc.UnusableRequest, match=re.escape(why)):
        msc.parse_args(["--database-url", "postgresql://x/y"] + argv)


def test_no_database_url_is_an_unusable_request(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(msc.UnusableRequest, match="no database url"):
        msc.parse_args([])


def test_no_flag_skips_the_backup_check_or_takes_a_backup():
    source = (SCRIPTS_DIR / "mma_stale_bout_cleanup.py").read_text(encoding="utf-8")
    flags = set(re.findall(r'add_argument\(\s*"(--[a-z-]+)"', source))
    assert flags == {
        "--apply",
        "--database-url",
        "--stale-after-hours",
        "--twin-window-hours",
        "--as-of",
        "--ack-list",
        "--max-deletes-per-card",
        "--max-deletes",
        "--max-retires",
        "--backup-dir",
        "--max-backup-age-hours",
    }
    for name in ("run_pg_dump", "upload_to_s3", "rotate_local_backups", ".unlink(", "upload_file"):
        assert name not in source, name


# --- the page -------------------------------------------------------------------------------------------------------

AS_OF = datetime(2026, 11, 28, 7, 40, tzinfo=timezone.utc)


def _anomalies():
    return msc.plan_rows(
        [
            facts(
                id="a3c2eb51-f8f4-4e02-8149-e70fc2d6bc0e",
                home="Sean Brady",
                away="Gabriel Bonfim",
                metadata={"redrawn_espn_id": "401911641"},
                match_date=datetime(2026, 11, 8, 1, 0, tzinfo=timezone.utc),
            ),
            facts(
                id="d183aa98-0892-4e05-beea-2aff33e2b42b",
                home="Tabatha Ricci",
                away="Fatima Kline",
                status="scheduled",
                metadata={},
                match_date=datetime(2026, 7, 18, 21, 0, tzinfo=timezone.utc),
            ),
            facts(),
        ],
        {},
    )


def test_the_page_for_anomalies_lists_them_newest_first_with_what_to_do():
    text = msc.page_text(3, False, "2 anomalies held", _anomalies(), AS_OF, 96)
    lines = text.splitlines()
    assert lines[0] == "mma_stale_bout_cleanup exit 3 (dry run): anomalies held"
    assert lines[1] == "PLAN delete=1 retire=0 keep=0 acked=0 wait=0 anomaly=2"
    # prod's Brady v Bonfim: a 01:00Z kickoff on ESPN's 2026-11-07 card. The page names the days to backfill;
    # read literally, "--dates <date>" beside this kickoff sent the operator to 11-08, a day with no card.
    assert lines[2] == (
        "- a3c2eb51 Sean Brady v Gabriel Bonfim 2026-11-08T01:00Z redrawn_unproven, held 16 days: "
        "backfill that card: backfill_results.py --sport mma --dates 2026-11-07,2026-11-08 (dry run, then --apply "
        "--expect-plan); a plan with results=0 read no card (the wrong days) and says nothing about the row; after "
        "an apply run compute_features_mma.py --all-finished --force; if the card was read and the row does not "
        "change, review, then add it to the ack list"
    )
    assert lines[3] == (
        "- d183aa98 Tabatha Ricci v Fatima Kline 2026-07-18T21:00Z scheduled_no_result, held 128 days: "
        + msc.REMEDIES["scheduled_no_result"].replace("<dates>", "2026-07-17,2026-07-18")
    )
    assert len(lines) == 4  # the delete is not a line: only what a person must look at
    assert all(line.split(": ", 1)[1] == msc.remedy(p) for line, p in zip(lines[2:], _anomalies()[:2]))


def test_held_days_counts_from_kickoff_plus_the_floor():
    (p,) = msc.plan_rows([facts(match_date=AS_OF - timedelta(hours=96, minutes=1))], {})
    assert msc.held_days(p, AS_OF, 96) == 0
    (p,) = msc.plan_rows([facts(match_date=AS_OF - timedelta(hours=96 + 24))], {})
    assert msc.held_days(p, AS_OF, 96) == 1


@pytest.mark.parametrize("code, apply, mode", [(1, True, "apply"), (2, False, "dry run"), (4, True, "apply")])
def test_the_page_for_any_other_code_is_one_sentence_naming_the_cause(code, apply, mode):
    cause = "backup precondition: no dump of betting_system in /app/backups"
    text = msc.page_text(code, apply, cause, _anomalies(), AS_OF, 96)
    assert text == f"mma_stale_bout_cleanup exit {code} ({mode}): {cause}"
    assert "\n" not in text


ENV_ON = {"ENABLE_TELEGRAM_NOTIFICATIONS": "true", "TELEGRAM_BOT_TOKEN": "123:secret", "TELEGRAM_CHAT_ID": "42"}


def test_send_plain_text_sends_one_message_without_markup():
    tn = msc.telegram_notify
    with patch.dict("os.environ", ENV_ON, clear=False), patch.object(tn, "requests") as req:
        req.post.return_value.raise_for_status.return_value = None
        assert tn.send_plain_text("exit 3: <b>not markup</b> & more") == tn.PLAIN_SENT
    assert req.post.call_count == 1
    (url,), kwargs = req.post.call_args
    assert url == "https://api.telegram.org/bot123:secret/sendMessage" and kwargs["timeout"] == 10
    assert kwargs["json"] == {
        "chat_id": "42",
        "text": "exit 3: <b>not markup</b> & more",
        "disable_web_page_preview": True,
    }
    assert "parse_mode" not in kwargs["json"]


@pytest.mark.parametrize(
    "env",
    [
        {**ENV_ON, "ENABLE_TELEGRAM_NOTIFICATIONS": "false"},
        {**ENV_ON, "TELEGRAM_BOT_TOKEN": ""},
        {**ENV_ON, "TELEGRAM_CHAT_ID": ""},
    ],
)
def test_send_plain_text_says_so_when_the_channel_is_off(env, caplog):
    tn = msc.telegram_notify
    with patch.dict("os.environ", env, clear=False), patch.object(tn, "requests") as req:
        with caplog.at_level(logging.WARNING):
            assert tn.send_plain_text("exit 4") == tn.PLAIN_DISABLED
    req.post.assert_not_called()
    assert [r.levelname for r in caplog.records] == ["WARNING"] and "page not sent" in caplog.text


def test_send_plain_text_cuts_a_long_text_under_the_limit():
    tn = msc.telegram_notify
    with patch.dict("os.environ", ENV_ON, clear=False), patch.object(tn, "requests") as req:
        req.post.return_value.raise_for_status.return_value = None
        tn.send_plain_text("first line\n" + "x" * 9000)
        tn.send_plain_text("y" * 3899)
    long, short = (c.kwargs["json"]["text"] for c in req.post.call_args_list)
    assert len(long) < 3900 and long.startswith("first line\n") and long.endswith("(truncated)")
    assert short == "y" * 3899  # under the limit: sent whole


def test_send_plain_text_reports_a_failed_send_at_error_without_the_token(caplog):
    tn = msc.telegram_notify

    class Boom(Exception):
        pass

    with patch.dict("os.environ", ENV_ON, clear=False), patch.object(tn, "requests") as req:
        req.RequestException = Boom
        req.post.side_effect = Boom("404 Client Error for url: https://api.telegram.org/bot123:secret/sendMessage")
        with caplog.at_level(logging.WARNING):
            assert tn.send_plain_text("exit 1") == tn.PLAIN_FAILED
    assert [r.levelname for r in caplog.records] == ["ERROR"]
    assert "123:secret" not in caplog.text and "bot<token>/sendMessage" in caplog.text


def test_send_plain_text_takes_an_http_error_answer_for_a_failed_send(caplog):
    """sendMessage answering 400 (a bad chat id), 401 (a bad token) or 429 is not an exception from
    requests.post: only raise_for_status turns the answer into one. Without that call a page Telegram refused
    would be reported as sent, with nothing in the log."""
    tn = msc.telegram_notify

    class Boom(Exception):
        pass

    with patch.dict("os.environ", ENV_ON, clear=False), patch.object(tn, "requests") as req:
        req.RequestException = Boom
        req.post.return_value.raise_for_status.side_effect = Boom(
            "400 Client Error: Bad Request for url: https://api.telegram.org/bot123:secret/sendMessage"
        )
        with caplog.at_level(logging.WARNING):
            assert tn.send_plain_text("exit 3") == tn.PLAIN_FAILED
    assert req.post.call_count == 1 and req.post.return_value.raise_for_status.call_count == 1
    assert [r.levelname for r in caplog.records] == ["ERROR"] and "400 Client Error" in caplog.text
    assert "123:secret" not in caplog.text and "bot<token>/sendMessage" in caplog.text


def test_notify_pages_once_for_a_non_zero_exit_and_never_raises(monkeypatch, caplog):
    sent = []
    monkeypatch.setattr(msc.telegram_notify, "send_plain_text", lambda text: sent.append(text) or "sent")
    msc.notify(msc.Outcome(0), True, 96)
    assert sent == []
    msc.notify(msc.Outcome(3, "2 anomalies held", _anomalies(), AS_OF), False, 96)
    msc.notify(msc.Outcome(4, "backup precondition: too old"), True, 96)
    assert len(sent) == 2 and sent[0].startswith("mma_stale_bout_cleanup exit 3 (dry run): anomalies held\nPLAN ")
    assert sent[1] == "mma_stale_bout_cleanup exit 4 (apply): backup precondition: too old"

    def boom(text):
        raise RuntimeError("no network stack")

    monkeypatch.setattr(msc.telegram_notify, "send_plain_text", boom)
    with caplog.at_level(logging.ERROR):
        msc.notify(msc.Outcome(1, "the run failed"), True, 96)  # logged, not raised
    assert "could not be sent" in caplog.text and "no network stack" in caplog.text


def test_main_pages_and_exits_2_on_an_unusable_request(monkeypatch, caplog):
    sent = []
    monkeypatch.setattr(msc.telegram_notify, "send_plain_text", lambda text: sent.append(text) or "sent")
    monkeypatch.setattr(msc.psycopg2, "connect", lambda *a, **k: pytest.fail("connected on an unusable request"))
    with caplog.at_level(logging.ERROR):
        assert msc.main(["--database-url", "postgresql://x/y", "--apply", "--stale-after-hours", "24"]) == 2
    assert sent == [
        "mma_stale_bout_cleanup exit 2 (apply): unusable request: --stale-after-hours must be >= 96 "
        "(the results sweep's look-back)"
    ]
    assert "REFUSED (exit 2)" in caplog.text


def test_main_exits_1_on_a_malformed_ack_list_before_it_connects(monkeypatch, tmp_path, caplog):
    sent = []
    monkeypatch.setattr(msc.telegram_notify, "send_plain_text", lambda text: sent.append(text) or "sent")
    monkeypatch.setattr(msc.psycopg2, "connect", lambda *a, **k: pytest.fail("connected with a bad ack list"))
    bad = _acks(tmp_path, f"{ROW},open_rec,seen")
    with caplog.at_level(logging.ERROR):
        assert msc.main(["--database-url", "postgresql://x/y", "--ack-list", str(bad)]) == 1
        assert msc.main(["--database-url", "postgresql://x/y", "--ack-list", str(tmp_path / "gone.csv")]) == 1
    assert len(sent) == 2 and all(
        s.startswith("mma_stale_bout_cleanup exit 1 (dry run): the ack list is unusable") for s in sent
    )


def test_main_exits_1_and_pages_on_an_ack_list_in_another_encoding(monkeypatch, tmp_path, caplog):
    """A list edited in a spreadsheet and saved as cp1252 (prod's stale rows include Yañez and Lorenço) used to
    leave main() as an uncaught UnicodeDecodeError: a bare traceback, no refusal line and no page."""
    sent = []
    monkeypatch.setattr(msc.telegram_notify, "send_plain_text", lambda text: sent.append(text) or "sent")
    monkeypatch.setattr(msc.psycopg2, "connect", lambda *a, **k: pytest.fail("connected with a bad ack list"))
    bad = tmp_path / "acks.csv"
    bad.write_bytes(f"match_id,reason,evidence\n{ROW},cancel_unproven,Adrian Yañez: reviewed\n".encode("cp1252"))
    with caplog.at_level(logging.ERROR):
        assert msc.main(["--database-url", "postgresql://x/y", "--ack-list", str(bad)]) == 1
    assert len(sent) == 1 and sent[0].startswith("mma_stale_bout_cleanup exit 1 (dry run): the ack list is unusable: ")
    assert "not a UTF-8 CSV file (UnicodeDecodeError" in sent[0]
    assert "ERROR: the ack list is unusable" in caplog.text and "Traceback" not in caplog.text


def test_main_exits_1_and_pages_when_the_database_cannot_be_reached(monkeypatch, tmp_path, caplog):
    sent = []
    monkeypatch.setattr(msc.telegram_notify, "send_plain_text", lambda text: sent.append(text) or "sent")
    acks = tmp_path / "acks.csv"
    acks.write_text("match_id,reason,evidence\n", encoding="utf-8")

    def refused(*args, **kwargs):
        raise msc.psycopg2.OperationalError('connection to server at "db" (10.0.0.5), port 5432 failed: refused\n')

    monkeypatch.setattr(msc.psycopg2, "connect", refused)
    with caplog.at_level(logging.ERROR):
        assert msc.main(["--database-url", "postgresql://x/y", "--ack-list", str(acks), "--apply"]) == 1
    assert sent == [
        "mma_stale_bout_cleanup exit 1 (apply): cannot connect to the database: connection to server at "
        '"db" (10.0.0.5), port 5432 failed: refused'
    ]
    assert "ERROR: cannot connect to the database" in caplog.text


def test_main_exits_1_and_pages_when_the_run_itself_fails(monkeypatch, caplog):
    sent = []

    class Conn:
        closed = False

        def close(self):
            self.closed = True

    conn = Conn()
    monkeypatch.setattr(msc.telegram_notify, "send_plain_text", lambda text: sent.append(text) or "sent")
    monkeypatch.setattr(msc.psycopg2, "connect", lambda *a, **k: conn)

    def broken(conn, opts, acks):
        raise KeyError("a bug")

    monkeypatch.setattr(msc, "run", broken)
    with caplog.at_level(logging.ERROR):
        assert msc.main(["--database-url", "postgresql://x/y"]) == 1
    assert conn.closed and len(sent) == 1 and "the run failed: KeyError" in sent[0]
    assert "Traceback" in caplog.text  # the bug is in the log, not swallowed
