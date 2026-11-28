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
    # 8. cancelled, no twin
    ("a void rec filed on the row", facts(recs_by_match=("void",)), "KEEP", "rec_home", None),
    ("a history row filed on the row", facts(history_by_match=2), "KEEP", "rec_home", None),
    (
        "the rec home beats missing proof and an ESPN id",
        facts(metadata={"redrawn_espn_id": "1"}, espn_id="1", recs_by_match=("lost",)),
        "KEEP",
        "rec_home",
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
        "backfill that card: backfill_results.py --sport mma --dates <date> (dry run, then --apply --expect-plan)"
    )
    assert r["scheduled_no_result"].startswith(backfill) and r["redrawn_unproven"] == r["scheduled_no_result"]
    assert r["pair_row_nearby"].startswith("one bout on two rows: merge_mma_fighters.py with a reviewed fold")
    for part in ("repair_fixture_orphans.py --sport mma dry run", "--expect-rows", "merge_delete", "--hold-list"):
        assert part in r["unpinned_duplicate"]
    assert "grade_completed_matches.py --match-id <twin>" in r["unpinned_duplicate"]
    assert r["unpinned_duplicate"].endswith("check that card's fetch_upcoming logs")
    assert r["possible_second_spelling"].startswith("one fighter under two rows? merge_mma_fighters.py")
    assert "repair_stranded_recs.py" in r["open_rec"] and "ack list" not in r["open_rec"]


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


def test_the_committed_ack_list_is_a_header_and_comments_only():
    path = SCRIPTS_DIR / "data" / "mma_stale_bout_acks.csv"
    assert path == msc.ACK_LIST_PATH and msc.load_acks(path) == {}
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [ln for ln in lines if not ln.startswith("#")] == ["match_id,reason,evidence"]
    assert sum(ln.startswith("#") for ln in lines) >= 1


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
    ],
)
def test_a_malformed_ack_list_is_refused(tmp_path, rows, header, why):
    p = _acks(tmp_path, *rows, header=header or "match_id,reason,evidence")
    with pytest.raises(msc.AckListError, match=re.escape(why)):
        msc.load_acks(p)


def test_a_missing_ack_list_is_an_error_not_an_empty_list(tmp_path):
    with pytest.raises(OSError):
        msc.load_acks(tmp_path / "nope.csv")


def test_an_ack_holds_only_the_anomaly_it_names():
    redrawn = facts(metadata={"redrawn_espn_id": "401928114"})
    ack = {ROW: msc.Ack(ROW, "redrawn_unproven", "reviewed")}
    (p,) = msc.plan_rows([redrawn], ack)
    assert p.decision == msc.Decision("KEEP", "acked") and p.classified.reason == "redrawn_unproven"
    assert msc.summarize([p]) == {"delete": 0, "retire": 0, "keep": 0, "acked": 1, "wait": 0, "anomaly": 0}
    assert msc.stale_acks([p], ack) == []
    # the same id, another class: reported again, and the ack is called stale
    for other in (facts(metadata={}), facts(), fork(), facts(recs_by_match=("void",))):
        (q,) = msc.plan_rows([other], ack)
        assert q.decision == q.classified == msc.classify(other)
        (sentence,) = msc.stale_acks([q], ack)
        assert ROW in sentence and "redrawn_unproven" in sentence and q.classified.reason in sentence


def test_an_open_rec_is_never_acked_whatever_the_list_says():
    row = facts(recs_by_match=("pending",))
    (p,) = msc.plan_rows([row], {ROW: msc.Ack(ROW, "open_rec", "typed past load_acks")})
    assert p.decision == msc.Decision("ANOMALY", "open_rec")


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
    plan = msc.plan_rows([older, at, newer, unknown], {})
    assert [p.decision.action for p in plan] == ["DELETE"] * 4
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


# --- exit codes and the plan line -----------------------------------------------------------------------------------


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
    (d, r, a) = msc.plan_rows([facts(), fork(), facts(metadata={})], {ROW: msc.Ack(ROW, "cancel_unproven", "seen")})
    assert (
        msc.row_line(d)
        == f"ROW {ROW} Gabriel Lorenço v Alvin Hines 2026-11-07T22:00Z cancelled -> DELETE dropped_from_card"
    )
    assert msc.row_line(r).endswith(f"scheduled -> RETIRE pinned_duplicate twin={TWIN}")
    assert msc.row_line(a).endswith("cancelled -> KEEP acked (cancel_unproven)")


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
    assert "m.status <> 'finished'" in msc.CANDIDATES_SQL
    assert "now()" not in msc.CANDIDATES_SQL.lower()  # staleness is measured from as_of, in every statement


def test_every_guard_is_in_its_statement_and_only_matches_is_ever_written():
    for name, predicate in msc.DELETE_GUARDS:
        assert f"AND {predicate}" in msc.DELETE_SQL, name
    for name, predicate in msc.RETIRE_GUARDS:
        assert f"AND {predicate}" in msc.RETIRE_SQL, name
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
    assert lines[2] == (
        "- a3c2eb51 Sean Brady v Gabriel Bonfim 2026-11-08T01:00Z redrawn_unproven, held 16 days: "
        + msc.REMEDIES["redrawn_unproven"]
    )
    assert lines[3] == (
        "- d183aa98 Tabatha Ricci v Fatima Kline 2026-07-18T21:00Z scheduled_no_result, held 128 days: "
        + msc.REMEDIES["scheduled_no_result"]
    )
    assert len(lines) == 4  # the delete is not a line: only what a person must look at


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
