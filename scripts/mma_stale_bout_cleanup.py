"""Clear stale MMA (UFC) bouts, unattended: the daily job behind the user's
"Can we have the MMA bouts automatically cleared?" (2026-11-28).

A stale bout is an MMA `matches` row that is not 'finished' and whose kickoff is
more than --stale-after-hours (96, never less: the results sweep looks 3 days
back, so the pipeline can no longer touch it) before the run. Until now only
operator-run tools cleared them, and the one that deletes them
(repair_fixture_orphans.py --sport mma) never reads metadata: on 2026-11-28 its
plan would have deleted a bout that was FOUGHT (Bashi v Calderon, 2026-11-07,
stuck 'cancelled' by the re-draw trap). That tool must not run unattended; this
one is narrow enough to.

TWO WRITES, NOTHING ELSE
------------------------
DELETE  a 'cancelled' row that carries ESPN's own never-fought proof — the
        shape fetch_upcoming.cancel_dropped_bouts writes once a finished card
        no longer lists the bout (status_source espn_scoreboard, espn_status
        DROPPED_FROM_CARD) — and only when nothing suggests the bout was fought
        under another row: no finished twin, no other row for the two fighters
        nearby, no ESPN competition id left on it, no rec of any kind, and no
        sign that one of its fighters fought the "other" one under a second
        fighter row. Its predictions, prices and feature rows go with it (the
        foreign keys cascade); every one of them is archived first.
RETIRE  a duplicate of a finished bout that a settled rec still pins through
        its prediction: status 'cancelled' plus metadata.orphan_of = <the
        finished twin> and orphan_note. This is the LABEL soccer uses
        (repair_fixture_orphans.CANCEL_PINNED_SQL): the grader and both
        fetch_upcoming upserts treat such a row as final. Nothing moves and no
        rec is rewritten: a rec's prediction stays where the rec put it. A
        duplicate no rec pins is NOT labelled; the operator merge tool owns it.

Everything else is HELD and reported on every run:
KEEP    expected for ever (INFO): a bout a rec is filed on that would
        otherwise be DELETEd (rec_home: the same never-fought proof and the
        same checks; the rec's foreign key is why the row stays. A second rec
        that reaches the row only through its prediction does not change that:
        rec_filed_elsewhere is reported only when nothing is filed on the
        row), a duplicate this tool retired (retired_duplicate), a row on the
        ack list.
WAIT    a write that waits one more night (INFO): the row changed after the
        backup this run accepted was taken (backup_soak).
ANOMALY a row a person must look at (ERROR, with a remedy sentence: REMEDIES,
        filled in from the row by remedy()). Any anomaly makes the run exit 3
        AFTER the safe writes commit, every day until it is resolved or
        acknowledged.
A rec on a cancelled row is NOT a reason to keep it quietly: the grader voids
every open rec on a cancelled bout 72 h after kickoff, fought or not. A
cancelled row without the never-fought proof (a re-drawn slot no finished card
has spoken for, ESPN's own cancel, an operator's) is an ANOMALY with or without
a rec, so a fought bout whose result missed its row is reported until the
result lands or a person acknowledges it.

THE ACK LIST (--ack-list, default scripts/data/mma_stale_bout_acks.csv)
----------------------------------------------------------------------
Columns match_id, reason, evidence; '#' lines are comments; every field filled;
UTF-8. An ANOMALY whose reason equals the listed reason becomes KEEP acked. So
does a planned WRITE listed under its own reason (dropped_from_card for a
DELETE, pinned_duplicate for a RETIRE): that is how a person holds a row this
tool would write, e.g. one whose delete or label was reversed by hand. A
listed row is never written, whatever reason it is listed under: a planned
write listed under any other reason is ANOMALY ack_mismatch (exit 3), whose
remedy names the reason to list it under (removing the line lets the write go
ahead). Any other row that classifies otherwise is never acked (a stale ack is
logged at WARNING), and open_rec can never be listed. The list never makes the
tool write a row it would not write on its own, but a held write does not
count toward the caps: holding rows of an over-cap plan lets the rest be
written. A missing or malformed list is exit 1.

PRECONDITIONS AND SHAPE OF --apply
----------------------------------
1. Plan in a READ ONLY transaction (the same lock_timeout and
   statement_timeout as the write: a table lock held by a migration is exit 1,
   never an unbounded wait): facts -> classify (pure) -> ack list. The plan is
   logged (ROW lines, the PLAN line) and the caps are evaluated in both modes:
   deletes per card, deletes in total, retires. Over any cap is exit 2 with
   nothing of either kind written.
2. Backup: the newest dump of this database in --backup-dir that B2 holds with
   the same byte size (BACKUP_S3_BUCKET set; a dump B2 does not hold yet is
   skipped, an unverifiable one refuses) — or, without a bucket, the newest
   local dump — must be at most --max-backup-age-hours old by the real clock.
   Anything else is exit 4 with nothing written. No backup is ever TAKEN here
   and no flag skips the check. A dry run performs the same check for
   information only. A planned write whose row changed after that dump's stamp
   waits (WAIT backup_soak): the dump must hold what is deleted.
3. One REPEATABLE READ transaction (lock_timeout 10s, statement_timeout 60s):
   lock the planned rows FOR UPDATE and the RETIRE twins FOR SHARE, re-read the
   facts with the plan's own SQL and re-classify. The write rows and their
   guard values must equal the plan, else nothing is written (exit 1; the next
   run retries). Then: the archive (gzip JSONL, exclusive create, fsynced,
   named *.pending), one guarded DELETE over the planned ids, one guarded
   UPDATE per retired row, and the gates — returned ids equal the plan; every
   rec row unchanged (md5); betting_history unchanged; finished MMA bouts
   unchanged; MMA bouts down by exactly the deletes; nothing left that
   references a deleted id. Any failure rolls everything back (exit 1) and
   renames the archive *.rolledback.
4. COMMIT, then the archive loses its .pending suffix. A *.pending file left
   behind means the run died around the commit (check whether its rows exist),
   or that only the rename failed (the run committed, says so, and exits 1).

The archive holds, per written row, the full matches row with action, reason,
twin and price counts, and for every deleted row each row of every table the
foreign-key catalog (pg_constraint) shows cascading from matches(id),
transitively. A reference onto matches or a cascaded table that is NOT ON
DELETE CASCADE must have no row for the delete set, or nothing is written.

EXIT CODES
----------
0  done, or nothing to do.
1  an error, drift since the plan, a busy row, or a refused guard or gate
   (rolled back; if the error came from COMMIT itself the outcome is unknown,
   and if it came from the archive's rename after COMMIT the writes are in: the
   ERROR line and the page say so).
2  over a cap, or an unusable request (a bad flag, --stale-after-hours < 96, a
   bad --as-of, no database url) — nothing written.
3  anomalies present (the safe writes are committed).
4  the backup precondition failed — nothing written.
On any non-zero exit one best-effort plain-text Telegram message is sent
(telegram_notify.send_plain_text); it never changes the exit code.

KNOWN LIMITS (loud, not silent)
-------------------------------
* A re-drawn bout ESPN lists again in the other fighter order or at a moved
  kickoff, under the same id or a new one, still forks a new row; the released
  row then surfaces here as ANOMALY pair_row_nearby / unpinned_duplicate.
* ESPN's own STATUS_CANCELED on a bout is not accepted as delete proof
  (ANOMALY cancel_unproven; review, then ack).
* A retired duplicate keeps its odds and snapshots (a WARNING names the two
  whose twins hold none); a reviewed operator move is a recorded follow-up.
* Bout-less fighter (teams) rows are never touched.
* A matches row with no league (league_id NULL) has no sport and is never
  read; a row with no status is read and reported (stale_unknown_status), one
  with no updated_at is never written (no_updated_at). No code path writes any
  of the three.
* repair_fixture_orphans.py --sport mma reads no metadata and plans the rows
  this tool holds for a person as deletes; it refuses an MMA --apply that is
  not pinned row by row (--expect-rows).

REVERSAL: pause the DAG first (an unchanged row is planned again the next
morning); re-insert the archived rows in the archive's order (matches first,
then the tables below it); a RETIRE is reversed by removing the two metadata
keys and restoring the archived status; then list the row in the ack list
under dropped_from_card / pinned_duplicate to keep it (listed under another
reason it is still never written, but it is ANOMALY ack_mismatch, exit 3,
until the reason is corrected). OPERATIONS.md, "MMA stale bouts".

Usage (inside the api container; a dry run is the default):
    python /app/scripts/mma_stale_bout_cleanup.py
    python /app/scripts/mma_stale_bout_cleanup.py --apply
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import os
import re
import sys
import threading
from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import psycopg2
from psycopg2 import sql
from psycopg2.extras import RealDictCursor

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import backup_postgres as bp  # noqa: E402 - the dump listing and the B2 copy check, unchanged
import fetch_upcoming as fu  # noqa: E402 - read only: the drop-proof marker cancel_dropped_bouts writes
import grade_completed_matches as gc  # noqa: E402 - the orphan_of key the grader holds a duplicate's recs by
import repair_stranded_recs as rsr  # noqa: E402 - the twin-window bounds
import telegram_notify  # noqa: E402
from grading_outcomes import NO_WINNER_KEY, NO_WINNER_KINDS  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s - %(message)s")
logger = logging.getLogger("mma_stale_bout_cleanup")

TOOL = "mma_stale_bout_cleanup"
SPORT = "mma"
ACK_LIST_PATH = SCRIPTS_DIR / "data" / "mma_stale_bout_acks.csv"
ACK_FIELDS = ("match_id", "reason", "evidence")
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")

DEFAULT_STALE_AFTER_HOURS = 96
MIN_STALE_AFTER_HOURS = 96  # the results sweep looks 3 days back; never race it
DEFAULT_TWIN_WINDOW_HOURS = 72
PAIR_WINDOW_HOURS = 72  # another row for the same two fighters this close is the same booking, not a rematch
OTHER_BOUT_WINDOW_HOURS = 24  # one card: where a replacement opponent, or a second spelling, would be
DEFAULT_MAX_DELETES_PER_CARD = 6
DEFAULT_MAX_DELETES = 20
DEFAULT_MAX_RETIRES = 8
DEFAULT_MAX_BACKUP_AGE_HOURS = 30.0
BACKUP_CHECK_DEADLINE_SECONDS = 60  # the DAG kills the run at 300 s; a hung B2 call must end as exit 4 first
LOCK_TIMEOUT = "10s"
STATEMENT_TIMEOUT = "60s"

STATUS_SOURCE_ESPN = "espn_scoreboard"  # what cancel_dropped_bouts stamps beside fu.DROPPED_FROM_CARD
REDRAWN_KEY = "redrawn_espn_id"
OPEN_REC_STATUSES = ("pending", "placed")
RETIRABLE_STATUSES = ("scheduled", "cancelled")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_REFUSED = 2
EXIT_ANOMALY = 3
EXIT_BACKUP = 4

DELETE = "DELETE"
RETIRE = "RETIRE"
KEEP = "KEEP"
WAIT = "WAIT"
ANOMALY = "ANOMALY"
WRITE_ACTIONS = (DELETE, RETIRE)

REASON_DROPPED = "dropped_from_card"
REASON_PINNED_DUPLICATE = "pinned_duplicate"
REASON_RETIRED = "retired_duplicate"
REASON_REC_HOME = "rec_home"
REASON_ACKED = "acked"
REASON_SOAK = "backup_soak"
OPEN_REC = "open_rec"
UNPINNED_DUPLICATE = "unpinned_duplicate"
NO_UPDATED_AT = "no_updated_at"
ACK_MISMATCH = "ack_mismatch"  # plan_rows only: a listed row this run would write under another reason

# The writes a person can hold through the ack list, under the reason the ROW line prints -> the action it stops.
HOLDABLE_WRITES = {REASON_DROPPED: DELETE, REASON_PINNED_DUPLICATE: RETIRE}

PLAN_KEYS = ("delete", "retire", "keep", "acked", "wait", "anomaly")

_ACK = "review, then add it to the ack list"
# <dates> and <twin> are filled in per row by remedy(): the ESPN scoreboard days the bout's card can be filed
# under (card_days: the kickoff's UTC date is NOT always the card's day) and the finished twin's id.
_BACKFILL = "backfill that card: backfill_results.py --sport mma --dates <dates> (dry run, then --apply --expect-plan)"
_BACKFILL_NOTES = (
    "a plan with results=0 read no card (the wrong days) and says nothing about the row; after an apply run "
    "compute_features_mma.py --all-finished --force"
)
_BACKFILL_OR_ACK = f"{_BACKFILL}; {_BACKFILL_NOTES}; if the card was read and the row does not change, {_ACK}"
# Every reason classify() can return with ANOMALY -> the sentence that says what to do. Each ends in a tool that
# changes the facts or in the ack list (tests pin both, and that the keys are exactly classify's reasons). Where
# the tool that helps depends on the row itself (an open rec, a duplicate of a bout with no winner) this holds the
# sentence for the common case and the constants below it the others: remedy() picks.
REMEDIES: dict[str, str] = {
    OPEN_REC: (
        "an open rec sits on a stale duplicate of a finished bout: settle it from the twin <twin> with "
        "repair_stranded_recs.py --sport mma (dry run, then --apply); never acked"
    ),
    "orphan_label_inconsistent": f"the row carries orphan_of but is not a retired duplicate of a finished bout: {_ACK}",
    "stale_live": f"a bout left 'live' for days: {_ACK}",
    "stale_postponed": f"a bout left 'postponed' for days: {_ACK}",
    "stale_unknown_status": f"a status this tool does not know, or none at all: {_ACK}",
    "missing_fighter": f"the row has no home or away fighter: {_ACK}",
    "rec_filed_on_duplicate": f"a rec or betting_history row is filed on a duplicate of a finished bout: {_ACK}",
    "rec_filed_elsewhere": f"a rec's prediction sits on this row but the rec is filed on another row: {_ACK}",
    "duplicate_with_espn_id": f"a duplicate of a finished bout still holds an ESPN competition id: {_ACK}",
    UNPINNED_DUPLICATE: (
        "repair_fixture_orphans.py --sport mma dry run, then apply ONLY with --expect-rows listing exactly this row "
        "as merge_delete and --hold-list for every other planned row; then recompute features for the twin and "
        "grade_completed_matches.py --match-id <twin>; a new fork means an ingestion fault: check that card's "
        "fetch_upcoming logs"
    ),
    "ambiguous_twin": f"several finished rows for this pairing disagree or tie: {_ACK}",
    "pair_row_nearby": (
        "one bout on two rows: if the other row is finished, merge_mma_fighters.py with a reviewed fold (it folds "
        "only into a finished row); if not, a person removes one of the two in a reviewed write; a real second "
        f"bout: {_ACK}"
    ),
    "scheduled_no_result": _BACKFILL_OR_ACK,
    "redrawn_unproven": _BACKFILL_OR_ACK,
    "cancel_unproven": f"cancelled without ESPN's dropped-from-card proof: {_ACK}",
    "dropped_with_espn_id": f"a dropped bout still holds an ESPN competition id: {_ACK}",
    "possible_second_spelling": (
        f"one fighter under two rows? merge_mma_fighters.py; a real replacement opponent: {_ACK}"
    ),
    NO_UPDATED_AT: (
        "the row has no updated_at, so no backup can be shown to hold it and no write can be pinned to it; it is "
        f"never written: {_ACK}"
    ),
}
# An open rec that repair_stranded_recs.py does not plan (it reads 'pending' recs filed on a 'scheduled' row, or
# on a retired duplicate, whose finished twin has both scores; --void-no-twin is refused for MMA in code).
OPEN_REC_BACKFILL = (
    f"an open rec sits on a stale bout with no result on any row: {_BACKFILL}: a result settles the rec, and a "
    f"bout the finished card drops is cancelled and its rec voided by the grader; {_BACKFILL_NOTES}; if the card "
    "was read and the row does not change, the rec needs a reviewed manual void; never acked"
)
OPEN_REC_MANUAL = (
    "an open rec sits on a stale bout and no tool settles it as it stands: repair_stranded_recs.py --sport mma "
    "reads only 'pending' recs filed on a 'scheduled' row (or a retired duplicate) whose finished twin has both "
    "scores, so set a 'placed' rec back to 'pending' first; a twin with no winner, a rec filed on another row, or "
    "a cancelled row whose rec the grader did not void needs a reviewed manual settle or void; never acked"
)
# A duplicate of a bout with no winner: repair_fixture_orphans.py wants both scores of a twin, so it sees none.
UNPINNED_NO_WINNER = (
    "the finished twin <twin> is a bout with no winner, which repair_fixture_orphans.py does not take for a twin: "
    "its --sport mma dry run plans this row as delete_no_twin and moves nothing onto the twin; apply ONLY with "
    "--expect-rows listing exactly this row as delete_no_twin and --hold-list for every other planned row, or "
    f"{_ACK}"
)


# Not in REMEDIES (those are classify()'s reasons, the ones a row can be listed under, open_rec apart): this one
# is made by plan_rows from the ack list itself, and load_acks refuses it as a reason.
ACK_MISMATCH_REMEDY = (
    "the row is on the ack list under another reason, and this run would <write> it: a listed row is never "
    "written; to keep it, correct its reason in the ack list to <reason>; to let the write go ahead, remove it "
    "from the ack list"
)


class UnusableRequest(ValueError):
    """Arguments this tool refuses (exit 2, nothing read or written)."""


class AckListError(ValueError):
    """The ack list is missing a column, a field or names something it may not."""


class GuardError(RuntimeError):
    """A guarded write or an after-state gate found the database different from the plan."""


class DriftError(GuardError):
    """The write rows under the lock are not the ones the plan showed."""


# ---------------------------------------------------------------------------
# Facts and the pure classification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RecVia:
    """A rec whose prediction sits on the row; match_id is where the rec itself is filed."""

    rec_id: str
    status: str
    match_id: Optional[str]


@dataclass(frozen=True)
class Twin:
    """A finished row for the same home and away fighters inside the twin window."""

    id: str
    match_date: datetime
    home_score: Optional[int] = None
    away_score: Optional[int] = None
    no_winner: Optional[str] = None
    odds: int = 0
    snapshots: int = 0


@dataclass(frozen=True)
class PairRow:
    """Another row, not cancelled, for the same two fighters in either order inside PAIR_WINDOW_HOURS."""

    id: str
    status: str
    match_date: datetime


@dataclass(frozen=True)
class OtherBout:
    """A row, not cancelled, within OTHER_BOUT_WINDOW_HOURS in which ONE fighter of the candidate meets someone
    else: `shared` says which of the candidate's fighters ('home' / 'away'), the opponent is that someone else."""

    id: str
    shared: str
    opponent_id: Optional[str]
    opponent_athlete_id: Optional[str]


@dataclass(frozen=True)
class OrphanTarget:
    """The row metadata.orphan_of names."""

    exists: bool
    status: Optional[str] = None
    same_pair: bool = False


@dataclass(frozen=True)
class Facts:
    id: str
    status: Optional[str]  # NULL passes the column's CHECK: such a row is read and reported, never skipped
    match_date: datetime
    updated_at: Optional[datetime]
    home_team_id: Optional[str]
    away_team_id: Optional[str]
    home: str = "?"
    away: str = "?"
    metadata: dict = field(default_factory=dict)
    espn_id: Optional[str] = None  # the ESPN competition id on the row
    home_athlete_id: Optional[str] = None  # teams.external_ids.espn of each fighter
    away_athlete_id: Optional[str] = None
    recs_by_match: tuple[str, ...] = ()  # the status of every rec filed on the row
    history_by_match: int = 0
    recs_via_prediction: tuple[RecVia, ...] = ()
    twins: tuple[Twin, ...] = ()
    pair_rows: tuple[PairRow, ...] = ()
    other_bouts: tuple[OtherBout, ...] = ()
    orphan_target: Optional[OrphanTarget] = None
    odds: int = 0
    snapshots: int = 0


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    twin_id: Optional[str] = None


@dataclass(frozen=True)
class Planned:
    facts: Facts
    classified: Decision  # what classify() said
    decision: Decision  # after the ack list and the backup soak


TWIN_OK = "ok"
TWIN_NONE = "none"
TWIN_AMBIGUOUS = "ambiguous"


def _no_winner_kind(twin: Twin) -> Optional[str]:
    return twin.no_winner if twin.no_winner in NO_WINNER_KINDS else None


def has_result(twin: Twin) -> bool:
    """A finished row counts as the bout's result with both scores set, or with a valid no-winner marker (a draw
    or a no contest is stored finished with NULL scores). A label reads no score, so either will do."""
    return (twin.home_score is not None and twin.away_score is not None) or _no_winner_kind(twin) is not None


def select_twin(twins: Iterable[Twin], match_date: datetime) -> tuple[Optional[Twin], str]:
    """(twin, TWIN_OK) only for a single unambiguous finished twin: repair_stranded_recs.select_twin's rules with
    the no-winner kind added to the key. No twin -> TWIN_NONE; twins that disagree on (home score, away score,
    no-winner kind), or the two nearest tying on |kickoff difference| -> TWIN_AMBIGUOUS."""
    eligible = [t for t in twins if has_result(t)]
    if not eligible:
        return None, TWIN_NONE
    if len({(t.home_score, t.away_score, _no_winner_kind(t)) for t in eligible}) > 1:
        return None, TWIN_AMBIGUOUS

    def delta(t: Twin) -> float:
        return abs((t.match_date - match_date).total_seconds())

    ranked = sorted(eligible, key=lambda t: (delta(t), t.id))
    if len(ranked) > 1 and delta(ranked[0]) == delta(ranked[1]):
        return None, TWIN_AMBIGUOUS
    return ranked[0], TWIN_OK


def drop_proof(metadata: dict) -> bool:
    """ESPN's own never-fought proof, as cancel_dropped_bouts stamps it. metadata.redrawn_espn_id MAY be present
    (a re-drawn slot a finished card later proved absent); a retired duplicate (orphan_of) is never proof."""
    return (
        metadata.get("status_source") == STATUS_SOURCE_ESPN
        and metadata.get("espn_status") == fu.DROPPED_FROM_CARD
        and gc.ORPHAN_OF_KEY not in metadata
    )


def second_spelling_possible(f: Facts) -> bool:
    """One of our fighters, F, met C nearby. With D the row's OTHER fighter: only two ESPN athlete ids that are
    both present and different show that C is not D under a second fighter row (in which case the bout was fought)."""
    for bout in f.other_bouts:
        d = f.away_athlete_id if bout.shared == "home" else f.home_athlete_id
        c = bout.opponent_athlete_id
        if not (d and c and d != c):
            return True
    return False


def _anomaly(reason: str, twin_id: Optional[str] = None) -> Decision:
    return Decision(ANOMALY, reason, twin_id)


def classify(f: Facts) -> Decision:
    """The decision for one stale row. Pure; the first matching rule wins (the order is part of the contract:
    tests/unit/test_mma_stale_bout_cleanup.py walks every branch)."""
    md = f.metadata
    # 1. an open rec, however it reaches the row, is never something to clean around
    if any(s in OPEN_REC_STATUSES for s in f.recs_by_match) or any(
        r.status in OPEN_REC_STATUSES for r in f.recs_via_prediction
    ):
        return _anomaly(OPEN_REC)
    # 2. a row that carries the duplicate label
    if gc.ORPHAN_OF_KEY in md:
        target = f.orphan_target
        intact = target is not None and target.exists and target.status == "finished" and target.same_pair
        if f.status == "cancelled" and intact:
            return Decision(KEEP, REASON_RETIRED, str(md.get(gc.ORPHAN_OF_KEY)))
        return _anomaly("orphan_label_inconsistent")
    # 3. only 'scheduled' and 'cancelled' rows are this tool's
    if f.status not in RETIRABLE_STATUSES:
        return _anomaly(f"stale_{f.status}" if f.status in ("live", "postponed") else "stale_unknown_status")
    if not f.home_team_id or not f.away_team_id:
        return _anomaly("missing_fighter")
    twin, state = select_twin(f.twins, f.match_date)
    filed_here = bool(f.recs_by_match) or f.history_by_match > 0
    # 4. a duplicate of a finished bout: retired by label, and only when a settled rec pins it
    if state == TWIN_OK and twin is not None:
        if filed_here:
            return _anomaly("rec_filed_on_duplicate", twin.id)
        if any(r.match_id != twin.id for r in f.recs_via_prediction):
            return _anomaly("rec_filed_elsewhere", twin.id)
        if f.espn_id:
            return _anomaly("duplicate_with_espn_id", twin.id)
        if not f.recs_via_prediction:
            return _anomaly(UNPINNED_DUPLICATE, twin.id)
        if f.updated_at is None:  # the write is guarded on updated_at and soaked against it: NULL passes neither
            return _anomaly(NO_UPDATED_AT, twin.id)
        return Decision(RETIRE, REASON_PINNED_DUPLICATE, twin.id)
    # 5.
    if state == TWIN_AMBIGUOUS:
        return _anomaly("ambiguous_twin")
    # 6. no twin, but the two fighters have another live row nearby (any scores, either order)
    if f.pair_rows:
        return _anomaly("pair_row_nearby")
    # 7. a stale 'scheduled' row with no result anywhere is never junk by itself
    if f.status == "scheduled":
        return _anomaly("scheduled_no_result")
    # 8. cancelled, no twin. The row is DELETEd, or KEPT as a rec's home, only once every check below has passed:
    #    a rec filed on the row says nothing about whether the bout was fought (the grader voids every open rec on
    #    a cancelled row 72 h after kickoff, with no proof asked), so it must never turn an unproven cancel, a row
    #    that still holds an ESPN id or a possible second spelling into a quiet keeper. Those are the rows a missed
    #    result leaves behind, and the ones with a rec are the ones that carried money.
    if f.recs_via_prediction and not filed_here:
        return _anomaly("rec_filed_elsewhere")
    if not drop_proof(md):
        return _anomaly("redrawn_unproven" if REDRAWN_KEY in md else "cancel_unproven")
    if f.espn_id:
        return _anomaly("dropped_with_espn_id")
    if second_spelling_possible(f):
        return _anomaly("possible_second_spelling")
    if filed_here:  # proven never fought, and a rec or history row is filed on it: its home, kept for ever
        return Decision(KEEP, REASON_REC_HOME)
    if f.updated_at is None:
        return _anomaly(NO_UPDATED_AT)
    return Decision(DELETE, REASON_DROPPED)


# ---------------------------------------------------------------------------
# The remedy for an anomaly, filled in from the row (pure)
# ---------------------------------------------------------------------------


def card_days(match_date: datetime) -> str:
    """The value for backfill_results.py --dates: the ESPN scoreboard days this bout's card can be filed under.
    ESPN files a card under its US date, and a kickoff stored in UTC is on that date or on the next one (the
    2026-11-08T01:00Z main-card bouts are on the 2026-11-07 card). So both days are named: the day before the
    kickoff's UTC date, and that date. A day ESPN lists no card for adds nothing to the backfill's plan."""
    day = match_date.astimezone(timezone.utc).date()
    return f"{(day - timedelta(days=1)).isoformat()},{day.isoformat()}"


def _scored(twin: Optional[Twin]) -> bool:
    return twin is not None and twin.home_score is not None and twin.away_score is not None


def open_rec_remedy(f: Facts) -> str:
    """Which sentence helps with an open rec on this row. repair_stranded_recs.py settles a 'pending' rec filed
    on a 'scheduled' row (or on a retired duplicate) from a finished twin with both scores, and nothing else: it
    plans nothing without such a twin, refuses --void-no-twin for MMA and never reads 'placed'. A 'scheduled' row
    with no result anywhere is the results backfill's (it settles 'pending' and 'placed' alike). Everything else
    has no tool."""
    twin, state = select_twin(f.twins, f.match_date)
    open_here = [s for s in f.recs_by_match if s in OPEN_REC_STATUSES]
    filed_elsewhere = any(r.status in OPEN_REC_STATUSES and r.match_id != f.id for r in f.recs_via_prediction)
    repairable_row = f.status == "scheduled" or (f.status == "cancelled" and gc.ORPHAN_OF_KEY in f.metadata)
    if (
        repairable_row
        and state == TWIN_OK
        and _scored(twin)
        and open_here
        and all(s == "pending" for s in open_here)
        and not filed_elsewhere
    ):
        return REMEDIES[OPEN_REC]
    if f.status == "scheduled" and state == TWIN_NONE and not f.pair_rows and open_here and not filed_elsewhere:
        return OPEN_REC_BACKFILL
    return OPEN_REC_MANUAL


def remedy(p: Planned) -> str:
    """What to do about an ANOMALY row: the sentence for its reason (REMEDIES, or the variant these facts call
    for) with the row's own values in place of <dates> (card_days) and <twin> (the finished twin's id)."""
    f, d = p.facts, p.decision
    twin, state = select_twin(f.twins, f.match_date)
    if d.reason == ACK_MISMATCH:
        c = p.classified
        return ACK_MISMATCH_REMEDY.replace("<write>", f"{c.action} ({c.reason})").replace("<reason>", c.reason)
    if d.reason == OPEN_REC:
        text = open_rec_remedy(f)
    elif d.reason == UNPINNED_DUPLICATE and state == TWIN_OK and not _scored(twin):
        text = UNPINNED_NO_WINNER
    else:
        text = REMEDIES[d.reason]
    twin_id = d.twin_id or (twin.id if state == TWIN_OK and twin is not None else None)
    return text.replace("<dates>", card_days(f.match_date)).replace("<twin>", twin_id or "<twin>")


# ---------------------------------------------------------------------------
# The ack list, the soak, the caps, the exit code (all pure but load_acks' read)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Ack:
    match_id: str
    reason: str
    evidence: str


def load_acks(path: Path) -> dict[str, Ack]:
    """The reviewed ack list: match_id -> Ack. '#' lines are comments; every column present, every field filled,
    match_id a UUID listed once, reason an anomaly reason other than open_rec or a write to hold (HOLDABLE_WRITES).
    UTF-8, with or without a byte-order mark (a spreadsheet's "CSV UTF-8" writes one). Anything else raises
    AckListError, a file in another encoding or one the csv module cannot parse included (a missing file raises
    OSError): the run then exits 1 before it reads the database."""
    try:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            # strict, and no line break inside a field: read leniently, a quote left open swallows the next row
            # into this row's evidence, and a row listed to be kept is silently not listed
            reader = csv.DictReader((line for line in fh if not line.startswith("#")), strict=True)
            missing = [f for f in ACK_FIELDS if f not in (reader.fieldnames or [])]
            if missing:
                raise AckListError(f"{path}: missing column(s) {', '.join(missing)}")
            rows = list(reader)
    except (UnicodeError, csv.Error) as e:
        raise AckListError(
            f"{path}: not a UTF-8 CSV file ({type(e).__name__}: {e}) — save it as UTF-8, one row per line"
        ) from e
    out: dict[str, Ack] = {}
    for n, raw in enumerate(rows, start=1):
        # DictReader files the fields past the last column under None, as a list
        fields = [v or "" for k, v in raw.items() if k is not None] + list(raw.get(None) or [])
        if any("\n" in v or "\r" in v for v in fields):
            raise AckListError(
                f"{path}: data row {n}: a line break inside a field (an unclosed quote?): one row per line"
            )
        r = {k: (v or "").strip() for k, v in raw.items() if k is not None}
        empty = [f for f in ACK_FIELDS if not r.get(f)]
        if empty:
            raise AckListError(f"{path}: data row {n}: empty {', '.join(empty)} — only reviewed rows with evidence")
        if not UUID_RE.match(r["match_id"]):
            raise AckListError(f"{path}: data row {n}: match_id {r['match_id']!r} is not a UUID")
        if r["match_id"] in out:
            raise AckListError(f"{path}: data row {n}: {r['match_id']} is listed twice")
        if r["reason"] == OPEN_REC:
            raise AckListError(f"{path}: data row {n}: {OPEN_REC} is never acked — settle or void the rec")
        if r["reason"] not in REMEDIES and r["reason"] not in HOLDABLE_WRITES:
            raise AckListError(
                f"{path}: data row {n}: {r['reason']!r} is not an anomaly reason ({', '.join(sorted(REMEDIES))}) "
                f"or a write to hold ({', '.join(sorted(HOLDABLE_WRITES))})"
            )
        out[r["match_id"]] = Ack(r["match_id"], r["reason"], r["evidence"])
    return out


def plan_rows(facts: Iterable[Facts], acks: dict[str, Ack]) -> list[Planned]:
    """classify() every row, then the ack list: an ANOMALY whose reason is the listed one becomes KEEP acked, and
    so does a DELETE or RETIRE listed under its own reason (a person holds the write: HOLDABLE_WRITES). A listed
    row is never written: a DELETE or RETIRE listed under any other reason becomes ANOMALY ack_mismatch (its
    remedy names the reason to list it under). The list never makes the tool write a row it would not write on
    its own. A held write does not count toward the caps, though (check_caps counts the plan after the holds):
    holding rows of an over-cap plan lets the rest be written. open_rec is never acked, whatever the list says."""
    out: list[Planned] = []
    for f in facts:
        d = classify(f)
        ack = acks.get(f.id)
        ackable = (d.action == ANOMALY and d.reason != OPEN_REC) or HOLDABLE_WRITES.get(d.reason) == d.action
        decision = d
        if ackable and ack is not None and ack.reason == d.reason:
            decision = Decision(KEEP, REASON_ACKED, d.twin_id)
        elif ack is not None and d.action in WRITE_ACTIONS:
            # listed, under a reason that is not this write's own: the person listed the row to keep it, so the
            # write is held and the mismatch is reported (exit 3) until the entry is corrected or removed
            decision = Decision(ANOMALY, ACK_MISMATCH, d.twin_id)
        out.append(Planned(f, d, decision))
    return out


def stale_acks(plan: list[Planned], acks: dict[str, Ack]) -> list[str]:
    """One sentence per listed id that is no longer a candidate, or that now classifies otherwise."""
    by_id = {p.facts.id: p for p in plan}
    out = []
    for match_id, ack in sorted(acks.items()):
        p = by_id.get(match_id)
        if p is None:
            out.append(f"{match_id} ({ack.reason}) is no longer a stale MMA row")
        elif p.decision.reason != REASON_ACKED:
            out.append(
                f"{match_id} is listed as {ack.reason} but now classifies {p.classified.action} {p.classified.reason}"
            )
    return out


def apply_soak(plan: list[Planned], dump_stamp: datetime) -> list[Planned]:
    """A DELETE / RETIRE whose row is not older than the dump the backup check accepted waits for the next dump:
    the backup must hold the row as it is deleted or relabelled."""
    out = []
    for p in plan:
        fresh = p.facts.updated_at is None or p.facts.updated_at >= dump_stamp
        if p.decision.action in WRITE_ACTIONS and fresh:
            p = replace(p, decision=Decision(WAIT, REASON_SOAK, p.decision.twin_id))
        out.append(p)
    return out


def summarize(plan: list[Planned]) -> dict[str, int]:
    out = dict.fromkeys(PLAN_KEYS, 0)
    for p in plan:
        if p.decision.action == KEEP and p.decision.reason == REASON_ACKED:
            out["acked"] += 1
        else:
            out[p.decision.action.lower()] += 1
    return out


def plan_line(totals: dict[str, int]) -> str:
    return "PLAN " + " ".join(f"{k}={totals[k]}" for k in PLAN_KEYS)


def writes_of(plan: list[Planned], action: Optional[str] = None) -> list[Planned]:
    wanted = WRITE_ACTIONS if action is None else (action,)
    return [p for p in plan if p.decision.action in wanted]


def anomalies_of(plan: list[Planned]) -> list[Planned]:
    return [p for p in plan if p.decision.action == ANOMALY]


def check_caps(plan: list[Planned], max_deletes_per_card: int, max_deletes: int, max_retires: int) -> list[str]:
    """One sentence per cap the plan is over (empty: within every cap). A card emptied by an upstream fault trips
    the per-card cap; a backlog spread over several cards does not."""
    over = []
    deletes = writes_of(plan, DELETE)
    per_card: dict[str, int] = defaultdict(int)
    for p in deletes:
        per_card[str(p.facts.metadata.get("dropped_from_event") or "no card id")] += 1
    for card, n in sorted(per_card.items()):
        if n > max_deletes_per_card:
            over.append(f"{n} deletes on card {card} is over --max-deletes-per-card {max_deletes_per_card}")
    if len(deletes) > max_deletes:
        over.append(f"{len(deletes)} deletes is over --max-deletes {max_deletes}")
    retires = writes_of(plan, RETIRE)
    if len(retires) > max_retires:
        over.append(f"{len(retires)} retires is over --max-retires {max_retires}")
    return over


def exit_code(error: bool = False, over_cap: bool = False, backup_failed: bool = False, anomalies: bool = False) -> int:
    """The precedence 1 > 2 > 4 > 3 > 0: an error outranks a cap, a cap the backup, the backup an anomaly."""
    if error:
        return EXIT_ERROR
    if over_cap:
        return EXIT_REFUSED
    if backup_failed:
        return EXIT_BACKUP
    if anomalies:
        return EXIT_ANOMALY
    return EXIT_OK


def write_signature(plan: list[Planned]) -> dict[str, tuple]:
    """{id: (action, twin id, every value the write statement is guarded on)} for the write rows: what must be
    equal between the plan and the read under the lock."""
    out = {}
    for p in writes_of(plan):
        f = p.facts
        sig: tuple = (p.decision.action, p.decision.twin_id, f.match_date, f.home_team_id, f.away_team_id, f.updated_at)
        if p.decision.action == RETIRE:
            twin = next((t for t in f.twins if t.id == p.decision.twin_id), None)
            sig += (f.status, twin.match_date if twin else None)
        out[f.id] = sig
    return out


# ---------------------------------------------------------------------------
# Reading the facts
# ---------------------------------------------------------------------------

_WINDOW = "(%(window)s || ' hours')::interval"
_FLOOR = "m.match_date < %(as_of)s::timestamptz - (%(stale)s || ' hours')::interval"

CANDIDATES_SQL = f"""
    SELECT m.id::text AS id, m.status, m.match_date, m.updated_at,
           m.home_team_id::text AS home_team_id, m.away_team_id::text AS away_team_id,
           ht.name AS home, at.name AS away,
           m.metadata, m.external_ids->>'espn' AS espn_id,
           ht.external_ids->>'espn' AS home_athlete_id, at.external_ids->>'espn' AS away_athlete_id,
           (SELECT count(*) FROM betting_history h WHERE h.match_id = m.id) AS history_by_match,
           (SELECT count(*) FROM odds o WHERE o.match_id = m.id) AS odds,
           (SELECT count(*) FROM odds_snapshots s WHERE s.match_id = m.id) AS snapshots
      FROM matches m
      JOIN leagues l ON l.id = m.league_id
      LEFT JOIN teams ht ON ht.id = m.home_team_id
      LEFT JOIN teams at ON at.id = m.away_team_id
     WHERE l.sport = '{SPORT}'
       AND m.status IS DISTINCT FROM 'finished'
       AND {_FLOOR}
     ORDER BY m.match_date, m.id
"""
# IS DISTINCT FROM, here and in the two "any status but cancelled" facts below: status is nullable (NULL passes the
# column's CHECK), and `<>` would silently drop such a row from the candidates, or from the rows that hold one.

RECS_BY_MATCH_SQL = """
    SELECT r.match_id::text AS row_id, r.status
      FROM betting_recommendations r
     WHERE r.match_id = ANY(%(ids)s::uuid[])
     ORDER BY r.id
"""

RECS_VIA_PREDICTION_SQL = """
    SELECT p.match_id::text AS row_id, r.id::text AS rec_id, r.status, r.match_id::text AS rec_match_id
      FROM betting_recommendations r
      JOIN predictions p ON p.id = r.prediction_id
     WHERE p.match_id = ANY(%(ids)s::uuid[])
     ORDER BY r.id
"""

# The tool's OWN twin query (repair_stranded_recs.find_twins settles from the score and so wants both scores; a
# label does not): the same home and away ids, finished, inside the window, and a result of either kind.
TWINS_SQL = f"""
    SELECT c.id::text AS row_id, t.id::text AS id, t.match_date, t.home_score, t.away_score,
           t.metadata->>'{NO_WINNER_KEY}' AS no_winner,
           (SELECT count(*) FROM odds o WHERE o.match_id = t.id) AS odds,
           (SELECT count(*) FROM odds_snapshots s WHERE s.match_id = t.id) AS snapshots
      FROM matches c
      JOIN matches t ON t.id <> c.id AND t.home_team_id = c.home_team_id AND t.away_team_id = c.away_team_id
     WHERE c.id = ANY(%(ids)s::uuid[])
       AND t.status = 'finished'
       AND t.match_date >= c.match_date - {_WINDOW}
       AND t.match_date <= c.match_date + {_WINDOW}
       AND ((t.home_score IS NOT NULL AND t.away_score IS NOT NULL)
            OR t.metadata->>'{NO_WINNER_KEY}' = ANY(%(kinds)s))
     ORDER BY t.match_date, t.id
"""

# Any other row for the two fighters, either order, any scores, any status but 'cancelled' (the chosen twin is
# taken out in Python).
PAIR_ROWS_SQL = f"""
    SELECT c.id::text AS row_id, o.id::text AS id, o.status, o.match_date
      FROM matches c
      JOIN matches o ON o.id <> c.id
       AND ((o.home_team_id = c.home_team_id AND o.away_team_id = c.away_team_id)
         OR (o.home_team_id = c.away_team_id AND o.away_team_id = c.home_team_id))
     WHERE c.id = ANY(%(ids)s::uuid[])
       AND o.status IS DISTINCT FROM 'cancelled'
       AND o.match_date >= c.match_date - {_WINDOW}
       AND o.match_date <= c.match_date + {_WINDOW}
     ORDER BY o.match_date, o.id
"""

# Rows in which exactly ONE of the candidate's fighters meets someone else, around its kickoff. (A fighter row
# only ever appears in MMA bouts, so no sport filter: leaving one out can only hold a row back, never free it.)
# "Exactly one" is NULL-safe (COALESCE): a row whose other side has no fighter row at all (matches.home_team_id /
# away_team_id are nullable) is an other bout against an unknown opponent, and comes back with a NULL opponent,
# which second_spelling_possible() holds the candidate for. Without the COALESCE the `NOT (… AND …)` is NULL for
# such a row and the bout is silently dropped.
OTHER_BOUTS_SQL = f"""
    SELECT c.id::text AS row_id, o.id::text AS id,
           CASE WHEN c.home_team_id IN (o.home_team_id, o.away_team_id) THEN 'home' ELSE 'away' END AS shared,
           opp.id::text AS opponent_id, opp.external_ids->>'espn' AS opponent_athlete_id
      FROM matches c
      JOIN matches o ON o.id <> c.id
       AND (o.home_team_id IN (c.home_team_id, c.away_team_id) OR o.away_team_id IN (c.home_team_id, c.away_team_id))
       AND NOT COALESCE(o.home_team_id IN (c.home_team_id, c.away_team_id)
                        AND o.away_team_id IN (c.home_team_id, c.away_team_id), false)
      LEFT JOIN teams opp ON opp.id = CASE WHEN o.home_team_id IN (c.home_team_id, c.away_team_id)
                                           THEN o.away_team_id ELSE o.home_team_id END
     WHERE c.id = ANY(%(ids)s::uuid[])
       AND o.status IS DISTINCT FROM 'cancelled'
       AND o.match_date >= c.match_date - {_WINDOW}
       AND o.match_date <= c.match_date + {_WINDOW}
     ORDER BY o.match_date, o.id
"""

ORPHAN_TARGETS_SQL = f"""
    SELECT c.id::text AS row_id, t.status,
           (t.home_team_id = c.home_team_id AND t.away_team_id = c.away_team_id) AS same_pair
      FROM matches c
      JOIN matches t ON t.id::text = c.metadata->>'{gc.ORPHAN_OF_KEY}'
     WHERE c.id = ANY(%(ids)s::uuid[])
"""


def load_facts(cur, as_of: datetime, stale_after_hours: int, twin_window_hours: int) -> list[Facts]:
    """Every stale MMA row with the facts classify() reads. One snapshot: the caller's transaction is REPEATABLE
    READ, in the plan and under the lock alike."""
    cur.execute(CANDIDATES_SQL, {"as_of": as_of, "stale": str(stale_after_hours)})
    rows = [dict(r) for r in cur.fetchall()]
    ids = [r["id"] for r in rows]
    if not ids:
        return []
    recs: dict[str, list[str]] = defaultdict(list)
    via: dict[str, list[RecVia]] = defaultdict(list)
    twins: dict[str, list[Twin]] = defaultdict(list)
    pairs: dict[str, list[PairRow]] = defaultdict(list)
    others: dict[str, list[OtherBout]] = defaultdict(list)
    targets: dict[str, OrphanTarget] = {}
    cur.execute(RECS_BY_MATCH_SQL, {"ids": ids})
    for r in cur.fetchall():
        recs[r["row_id"]].append(r["status"])
    cur.execute(RECS_VIA_PREDICTION_SQL, {"ids": ids})
    for r in cur.fetchall():
        via[r["row_id"]].append(RecVia(r["rec_id"], r["status"], r["rec_match_id"]))
    cur.execute(TWINS_SQL, {"ids": ids, "window": str(twin_window_hours), "kinds": list(NO_WINNER_KINDS)})
    for r in cur.fetchall():
        twins[r["row_id"]].append(
            Twin(
                r["id"],
                r["match_date"],
                r["home_score"],
                r["away_score"],
                r["no_winner"],
                int(r["odds"]),
                int(r["snapshots"]),
            )
        )
    cur.execute(PAIR_ROWS_SQL, {"ids": ids, "window": str(PAIR_WINDOW_HOURS)})
    for r in cur.fetchall():
        pairs[r["row_id"]].append(PairRow(r["id"], r["status"], r["match_date"]))
    cur.execute(OTHER_BOUTS_SQL, {"ids": ids, "window": str(OTHER_BOUT_WINDOW_HOURS)})
    for r in cur.fetchall():
        others[r["row_id"]].append(OtherBout(r["id"], r["shared"], r["opponent_id"], r["opponent_athlete_id"]))
    cur.execute(ORPHAN_TARGETS_SQL, {"ids": ids})
    for r in cur.fetchall():
        targets[r["row_id"]] = OrphanTarget(True, r["status"], bool(r["same_pair"]))
    out = []
    for r in rows:
        md = r["metadata"] if isinstance(r["metadata"], dict) else {}
        chosen, _state = select_twin(twins[r["id"]], r["match_date"])
        out.append(
            Facts(
                id=r["id"],
                status=r["status"],
                match_date=r["match_date"],
                updated_at=r["updated_at"],
                home_team_id=r["home_team_id"],
                away_team_id=r["away_team_id"],
                home=r["home"] or "?",
                away=r["away"] or "?",
                metadata=md,
                espn_id=r["espn_id"] or None,
                home_athlete_id=r["home_athlete_id"] or None,
                away_athlete_id=r["away_athlete_id"] or None,
                recs_by_match=tuple(recs[r["id"]]),
                history_by_match=int(r["history_by_match"]),
                recs_via_prediction=tuple(via[r["id"]]),
                twins=tuple(twins[r["id"]]),
                pair_rows=tuple(p for p in pairs[r["id"]] if chosen is None or p.id != chosen.id),
                other_bouts=tuple(others[r["id"]]),
                orphan_target=targets.get(r["id"], OrphanTarget(False)) if gc.ORPHAN_OF_KEY in md else None,
                odds=int(r["odds"]),
                snapshots=int(r["snapshots"]),
            )
        )
    return out


# ---------------------------------------------------------------------------
# The two guarded writes
# ---------------------------------------------------------------------------
# Each statement is its guards, named: a test removes one at a time and shows the statement would then write a
# row it must not (tests/unit/test_mma_stale_bout_cleanup_pg.py), and classify() has a branch that holds the row
# failing each of them, so a guard that refuses under the lock is always drift, never a standing state.

_IS_MMA = f"EXISTS (SELECT 1 FROM leagues l WHERE l.id = m.league_id AND l.sport = '{SPORT}')"
_NO_ESPN_ID = "COALESCE(m.external_ids->>'espn', '') = ''"
_NO_REC_BY_MATCH = "NOT EXISTS (SELECT 1 FROM betting_recommendations r WHERE r.match_id = m.id)"
_NO_HISTORY_BY_MATCH = "NOT EXISTS (SELECT 1 FROM betting_history h WHERE h.match_id = m.id)"
_RECS_VIA = (
    "SELECT 1 FROM betting_recommendations r JOIN predictions p ON p.id = r.prediction_id WHERE p.match_id = m.id"
)
_TWIN = "SELECT 1 FROM matches t WHERE t.id = %(twin)s::uuid"

DELETE_GUARDS: tuple[tuple[str, str], ...] = (
    ("sport", _IS_MMA),
    ("status", "m.status = 'cancelled'"),
    ("proof_source", f"m.metadata->>'status_source' = '{STATUS_SOURCE_ESPN}'"),
    ("proof_status", f"m.metadata->>'espn_status' = '{fu.DROPPED_FROM_CARD}'"),
    ("no_orphan_label", f"NOT (m.metadata ? '{gc.ORPHAN_OF_KEY}')"),
    ("no_espn_id", _NO_ESPN_ID),
    ("match_date", "m.match_date = obs.match_date"),
    ("home", "m.home_team_id = obs.home_team_id"),
    ("away", "m.away_team_id = obs.away_team_id"),
    ("updated_at", "m.updated_at = obs.updated_at"),
    ("floor", _FLOOR),
    ("no_rec_by_match", _NO_REC_BY_MATCH),
    ("no_history_by_match", _NO_HISTORY_BY_MATCH),
    ("no_rec_via_prediction", f"NOT EXISTS ({_RECS_VIA})"),
)

RETIRE_GUARDS: tuple[tuple[str, str], ...] = (
    ("sport", _IS_MMA),
    ("status", "m.status = %(status)s"),
    ("status_allowed", "m.status IN ('scheduled', 'cancelled')"),
    ("match_date", "m.match_date = %(match_date)s"),
    ("home", "m.home_team_id = %(home)s::uuid"),
    ("away", "m.away_team_id = %(away)s::uuid"),
    ("updated_at", "m.updated_at = %(updated_at)s"),
    ("floor", _FLOOR),
    ("no_orphan_label", f"NOT (COALESCE(m.metadata, '{{}}'::jsonb) ? '{gc.ORPHAN_OF_KEY}')"),
    ("no_espn_id", _NO_ESPN_ID),
    ("no_rec_by_match", _NO_REC_BY_MATCH),
    ("no_history_by_match", _NO_HISTORY_BY_MATCH),
    ("pinned", f"EXISTS ({_RECS_VIA})"),
    ("no_open_rec", f"NOT EXISTS ({_RECS_VIA} AND r.status IN ('pending', 'placed'))"),
    ("recs_on_twin", f"NOT EXISTS ({_RECS_VIA} AND r.match_id IS DISTINCT FROM %(twin)s::uuid)"),
    ("twin_finished", f"EXISTS ({_TWIN} AND t.status = 'finished')"),
    ("twin_kickoff", f"EXISTS ({_TWIN} AND t.match_date = %(twin_match_date)s)"),
    ("twin_pair", f"EXISTS ({_TWIN} AND t.home_team_id = m.home_team_id AND t.away_team_id = m.away_team_id)"),
    # the twin window, as TWINS_SQL reads it: a finished row further off is another fight of the two, not this one
    (
        "twin_window",
        f"EXISTS ({_TWIN} AND t.match_date >= m.match_date - {_WINDOW} AND t.match_date <= m.match_date + {_WINDOW})",
    ),
)


def _where(guards: Iterable[tuple[str, str]]) -> str:
    return "".join(f"\n       AND {predicate}" for _name, predicate in guards)


def delete_sql(guards: Iterable[tuple[str, str]] = DELETE_GUARDS) -> str:
    """One DELETE over the planned ids, each row guarded on the values the plan observed (parallel arrays)."""
    return (
        """
    DELETE FROM matches m
     USING unnest(%(ids)s::uuid[], %(kickoffs)s::timestamptz[], %(homes)s::uuid[], %(aways)s::uuid[],
                  %(updated)s::timestamptz[]) AS obs(id, match_date, home_team_id, away_team_id, updated_at)
     WHERE m.id = obs.id"""
        + _where(guards)
        + "\n    RETURNING m.id::text AS id\n"
    )


def retire_sql(guards: Iterable[tuple[str, str]] = RETIRE_GUARDS) -> str:
    """Label one pinned duplicate: the status and the two metadata keys soccer's CANCEL_PINNED_SQL writes."""
    return (
        f"""
    UPDATE matches m
       SET status = 'cancelled',
           metadata = COALESCE(m.metadata, '{{}}'::jsonb)
                      || jsonb_build_object('{gc.ORPHAN_OF_KEY}', %(twin)s::text, 'orphan_note', %(note)s::text),
           updated_at = NOW()
     WHERE m.id = %(id)s::uuid"""
        + _where(guards)
        + "\n    RETURNING m.id::text AS id\n"
    )


DELETE_SQL = delete_sql()
RETIRE_SQL = retire_sql()

LOCK_ROWS_SQL = "SELECT id::text AS id FROM matches WHERE id = ANY(%s::uuid[]) ORDER BY id FOR UPDATE"
LOCK_TWINS_SQL = "SELECT id::text AS id FROM matches WHERE id = ANY(%s::uuid[]) ORDER BY id FOR SHARE"


def delete_params(rows: list[Planned], as_of: datetime, stale_after_hours: int) -> dict:
    rows = sorted(rows, key=lambda p: p.facts.id)
    return {
        "ids": [p.facts.id for p in rows],
        "kickoffs": [p.facts.match_date for p in rows],
        "homes": [p.facts.home_team_id for p in rows],
        "aways": [p.facts.away_team_id for p in rows],
        "updated": [p.facts.updated_at for p in rows],
        "as_of": as_of,
        "stale": str(stale_after_hours),
    }


def orphan_note(as_of: datetime) -> str:
    return f"{TOOL} {as_of.astimezone(timezone.utc).date().isoformat()}: duplicate of the finished bout"


def retire_params(
    p: Planned, as_of: datetime, stale_after_hours: int, twin_window_hours: int = DEFAULT_TWIN_WINDOW_HOURS
) -> dict:
    f = p.facts
    twin = next((t for t in f.twins if t.id == p.decision.twin_id), None)
    if twin is None:
        raise GuardError(f"retire {f.id}: the plan names twin {p.decision.twin_id}, which the facts do not hold")
    return {
        "id": f.id,
        "status": f.status,
        "match_date": f.match_date,
        "home": f.home_team_id,
        "away": f.away_team_id,
        "updated_at": f.updated_at,
        "twin": twin.id,
        "twin_match_date": twin.match_date,
        "window": str(twin_window_hours),
        "note": orphan_note(as_of),
        "as_of": as_of,
        "stale": str(stale_after_hours),
    }


def run_delete(cur, rows: list[Planned], as_of: datetime, stale_after_hours: int) -> list[str]:
    """The ids the guarded DELETE removed."""
    if not rows:
        return []
    cur.execute(DELETE_SQL, delete_params(rows, as_of, stale_after_hours))
    return sorted(r["id"] for r in cur.fetchall())


def run_retire(
    cur, p: Planned, as_of: datetime, stale_after_hours: int, twin_window_hours: int = DEFAULT_TWIN_WINDOW_HOURS
) -> list[str]:
    """The ids (one, or none when a guard refused) the guarded UPDATE labelled."""
    cur.execute(RETIRE_SQL, retire_params(p, as_of, stale_after_hours, twin_window_hours))
    return sorted(r["id"] for r in cur.fetchall())


# ---------------------------------------------------------------------------
# What a delete reaches (the foreign-key catalog), the archive, the gates
# ---------------------------------------------------------------------------

ROOT_TABLE = ("public", "matches")

FK_CATALOG_SQL = """
    SELECT c.conname AS name,
           cn.nspname AS child_schema, cc.relname AS child_table,
           pn.nspname AS parent_schema, pc.relname AS parent_table,
           c.confdeltype::text AS on_delete,
           ARRAY(SELECT a.attname::text FROM unnest(c.conkey) WITH ORDINALITY AS k(attnum, ord)
                   JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = k.attnum
                  ORDER BY k.ord) AS child_cols,
           ARRAY(SELECT a.attname::text FROM unnest(c.confkey) WITH ORDINALITY AS k(attnum, ord)
                   JOIN pg_attribute a ON a.attrelid = c.confrelid AND a.attnum = k.attnum
                  ORDER BY k.ord) AS parent_cols
      FROM pg_constraint c
      JOIN pg_class cc ON cc.oid = c.conrelid
      JOIN pg_namespace cn ON cn.oid = cc.relnamespace
      JOIN pg_class pc ON pc.oid = c.confrelid
      JOIN pg_namespace pn ON pn.oid = pc.relnamespace
     WHERE c.contype = 'f'
     ORDER BY cn.nspname, cc.relname, c.conname
"""

CASCADE = "c"  # pg_constraint.confdeltype: c cascade, a no action, r restrict, n set null, d set default


@dataclass(frozen=True)
class ForeignKey:
    name: str
    child: tuple[str, str]  # (schema, table)
    parent: tuple[str, str]
    on_delete: str
    child_cols: tuple[str, ...]
    parent_cols: tuple[str, ...]


FkPath = tuple[ForeignKey, ...]  # from matches down to the table the last key belongs to


@dataclass(frozen=True)
class Reach:
    """What deleting a matches row touches: `cascades` are the ON DELETE CASCADE paths (their rows go with it and
    are archived), `blockers` every other reference onto matches or a cascaded table (it must hold no row for the
    delete set), `unsupported` why the catalog is one this tool was not built for (then nothing is written)."""

    cascades: tuple[FkPath, ...]
    blockers: tuple[FkPath, ...]
    unsupported: tuple[str, ...] = ()


def load_foreign_keys(cur) -> list[ForeignKey]:
    cur.execute(FK_CATALOG_SQL)
    return [
        ForeignKey(
            r["name"],
            (r["child_schema"], r["child_table"]),
            (r["parent_schema"], r["parent_table"]),
            r["on_delete"],
            tuple(r["child_cols"]),
            tuple(r["parent_cols"]),
        )
        for r in cur.fetchall()
    ]


def delete_reach(fks: Iterable[ForeignKey], root: tuple[str, str] = ROOT_TABLE) -> Reach:
    """Walk the catalog down from `root`. Pure."""
    by_parent: dict[tuple[str, str], list[ForeignKey]] = defaultdict(list)
    for fk in fks:
        by_parent[fk.parent].append(fk)
    cascades: list[FkPath] = []
    blockers: list[FkPath] = []
    unsupported: list[str] = []
    frontier: list[tuple[FkPath, tuple[str, str]]] = [((), root)]
    while frontier:
        path, table = frontier.pop(0)
        for fk in sorted(by_parent.get(table, ()), key=lambda k: (k.child, k.name)):
            if fk.on_delete != CASCADE:
                blockers.append(path + (fk,))
                continue
            if fk.child == root or any(fk.child == step.child for step in path):
                unsupported.append(
                    f"{'.'.join(fk.child)} cascades back onto itself through {fk.name}: the rows a delete reaches "
                    "cannot be listed"
                )
                continue
            cascades.append(path + (fk,))
            frontier.append((path + (fk,), fk.child))
    return Reach(tuple(cascades), tuple(blockers), tuple(unsupported))


def path_label(path: FkPath) -> str:
    """'predictions.match_id' / 'predictions.match_id > notes.prediction_id': one name per way down."""
    return " > ".join(f"{fk.child[1]}.{'+'.join(fk.child_cols)}" for fk in path)


def _ident(table: tuple[str, str]) -> sql.Identifier:
    return sql.Identifier(*table)


def reach_query(path: FkPath) -> sql.Composable:
    """SELECT the rows of the last table of `path` that a delete of matches %(ids)s reaches through it."""
    query: sql.Composable = sql.SQL("SELECT r.* FROM {} r WHERE r.id = ANY(%(ids)s::uuid[])").format(_ident(ROOT_TABLE))
    for fk in path:
        query = sql.SQL("SELECT t.* FROM {child} t WHERE ({cols}) IN (SELECT {pcols} FROM ({inner}) s)").format(
            child=_ident(fk.child),
            cols=sql.SQL(", ").join(sql.SQL("t.") + sql.Identifier(c) for c in fk.child_cols),
            pcols=sql.SQL(", ").join(sql.SQL("s.") + sql.Identifier(c) for c in fk.parent_cols),
            inner=query,
        )
    return query


def reach_counts(cur, paths: Iterable[FkPath], ids: list[str]) -> dict[str, int]:
    """{path label: rows the delete of `ids` reaches through that path}, counted by the database."""
    out: dict[str, int] = {}
    for path in paths:
        cur.execute(sql.SQL("SELECT count(*) AS n FROM ({}) q").format(reach_query(path)), {"ids": ids})
        out[path_label(path)] = int(cur.fetchone()["n"])
    return out


def check_catalog(cur, reach: Reach, delete_ids: list[str]) -> None:
    """The catalog rule, before any write: nothing but ON DELETE CASCADE may reference what a delete removes."""
    if not delete_ids:
        return
    if reach.unsupported:
        raise GuardError(
            "the foreign-key catalog is not one this tool was reviewed for: " + "; ".join(reach.unsupported)
        )
    held = {label: n for label, n in reach_counts(cur, reach.blockers, delete_ids).items() if n}
    if held:
        raise GuardError(
            f"rows that do not cascade reference the delete set: {held} — a delete would fail or unlink them"
        )


def _jsonable(v: Any) -> Any:
    if isinstance(v, (datetime, date)):
        return v.isoformat()
    if isinstance(v, Decimal):
        return str(v)
    if isinstance(v, (bytes, memoryview)):
        return bytes(v).hex()
    return str(v)


def _j(v: Any) -> str:
    return json.dumps(v, default=_jsonable, sort_keys=True, ensure_ascii=False)


def archive_path(backup_dir: Path, now: Optional[datetime] = None) -> Path:
    """Where this run's archive is written first: *.pending until the COMMIT returned. UTC stamp (to the
    microsecond, as mma_orphan_cleanup's files) and pid: no two runs share a name, and the create is exclusive."""
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%S%fZ")
    return backup_dir / f"{TOOL}_{stamp}_{os.getpid()}.jsonl.gz.pending"


class ArchiveFile:
    """The reversal record of one run. Created exclusively as <name>.pending and fsynced (file and directory)
    before the first write statement; `commit` drops the suffix once COMMIT returned, `rollback` renames it
    <name>.rolledback. A file this object did not create is never touched."""

    SUFFIX = ".pending"

    def __init__(self, pending: Path):
        self.pending = pending
        self.final = pending.with_name(pending.name[: -len(self.SUFFIX)])
        self.rolledback = pending.with_name(self.final.name + ".rolledback")
        self.created = False
        self.rows = 0

    def write(self, lines: list[str]) -> None:
        fd = os.open(self.pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        self.created = True
        with os.fdopen(fd, "wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb") as gz:
                for line in lines:
                    gz.write((line + "\n").encode("utf-8"))
            raw.flush()
            os.fsync(raw.fileno())
        self._sync_directory()
        self.rows = len(lines)

    def _sync_directory(self) -> None:
        dfd = os.open(self.pending.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)

    def commit(self) -> Path:
        os.rename(self.pending, self.final)
        self._sync_directory()
        return self.final

    def rollback(self) -> Optional[Path]:
        if not self.created:
            return None
        os.rename(self.pending, self.rolledback)
        return self.rolledback


def _prices(p: Planned) -> dict:
    twin = next((t for t in p.facts.twins if t.id == p.decision.twin_id), None)
    out = {"odds": p.facts.odds, "odds_snapshots": p.facts.snapshots}
    if twin is not None:
        out.update({"twin_odds": twin.odds, "twin_odds_snapshots": twin.snapshots})
    return out


def write_archive(cur, archive: ArchiveFile, writes: list[Planned], reach: Reach) -> dict[str, int]:
    """Write the pre-image of everything the run is about to change, read from the locked rows: every written
    matches row and, for the deleted ones, every row each cascade path reaches (matches first, then the tables
    below in catalog order: the order to re-insert in). Returns {'matches' or path label: rows archived}."""
    writes = sorted(writes, key=lambda p: p.facts.id)
    cur.execute("SELECT * FROM matches WHERE id = ANY(%s::uuid[])", ([p.facts.id for p in writes],))
    rows = {str(r["id"]): dict(r) for r in cur.fetchall()}
    lines = []
    for p in writes:
        if p.facts.id not in rows:
            raise GuardError(f"archive: planned row {p.facts.id} is gone")
        lines.append(
            _j(
                {
                    "table": "matches",
                    "action": p.decision.action,
                    "reason": p.decision.reason,
                    "twin_id": p.decision.twin_id,
                    "prices": _prices(p),
                    "row": rows[p.facts.id],
                }
            )
        )
    counts = {"matches": len(lines)}
    delete_ids = [p.facts.id for p in writes if p.decision.action == DELETE]
    for path in reach.cascades if delete_ids else ():
        cur.execute(reach_query(path), {"ids": delete_ids})
        found = sorted(
            _j({"table": path[-1].child[1], "via": path_label(path), "row": dict(r)}) for r in cur.fetchall()
        )
        lines.extend(found)
        counts[path_label(path)] = len(found)
    archive.write(lines)
    return counts


COUNTS_SQL = f"""
    SELECT (SELECT md5(COALESCE(string_agg(ROW(r.id, r.match_id, r.prediction_id, r.status, r.profit_loss,
                                               r.actual_result, r.settled_at)::text, '|' ORDER BY r.id), ''))
              FROM betting_recommendations r) AS recs_md5,
           (SELECT count(*) FROM betting_history) AS history,
           (SELECT count(*) FROM betting_history WHERE match_id IS NULL) AS history_without_match,
           (SELECT count(*) FROM matches m JOIN leagues l ON l.id = m.league_id
             WHERE l.sport = '{SPORT}' AND m.status = 'finished') AS mma_finished,
           (SELECT count(*) FROM matches m JOIN leagues l ON l.id = m.league_id
             WHERE l.sport = '{SPORT}') AS mma_matches
"""


def read_counts(cur) -> dict:
    cur.execute(COUNTS_SQL)
    return dict(cur.fetchone())


def still_referenced(cur, reach: Reach, delete_ids: list[str]) -> dict[str, int]:
    """After the DELETE: the planned rows still in matches, and the rows of each first-level cascade table that
    still name a deleted id (every deeper table hangs off one of those, so none there means none below)."""
    cur.execute("SELECT count(*) AS n FROM matches WHERE id = ANY(%s::uuid[])", (delete_ids,))
    out = {"matches": int(cur.fetchone()["n"])}
    for path in reach.cascades:
        if len(path) != 1 or len(path[0].child_cols) != 1:
            continue
        fk = path[0]
        cur.execute(
            sql.SQL("SELECT count(*) AS n FROM {} t WHERE t.{} = ANY(%s::uuid[])").format(
                _ident(fk.child), sql.Identifier(fk.child_cols[0])
            ),
            (delete_ids,),
        )
        out[path_label(path)] = int(cur.fetchone()["n"])
    return {k: n for k, n in out.items() if n}


def check_gates(before: dict, after: dict, deleted: int) -> None:
    """The after-state, inside the transaction. Under REPEATABLE READ only this run's own writes can move it."""
    failed = []
    if after["recs_md5"] != before["recs_md5"]:
        failed.append("a betting_recommendations row changed")
    if after["history"] != before["history"]:
        failed.append(f"betting_history went {before['history']} -> {after['history']} rows")
    if after["history_without_match"] != before["history_without_match"]:
        failed.append(
            "betting_history rows without a match went "
            f"{before['history_without_match']} -> {after['history_without_match']}"
        )
    if after["mma_finished"] != before["mma_finished"]:
        failed.append(f"finished MMA bouts went {before['mma_finished']} -> {after['mma_finished']}")
    if before["mma_matches"] - after["mma_matches"] != deleted:
        failed.append(f"MMA bouts fell by {before['mma_matches'] - after['mma_matches']}, the plan deletes {deleted}")
    if failed:
        raise GuardError("the after-state does not hold inside the transaction: " + "; ".join(failed))


# ---------------------------------------------------------------------------
# The backup precondition
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BackupResult:
    ok: bool
    detail: str
    stamp: Optional[datetime] = None  # the accepted dump's name stamp (UTC)
    path: Optional[Path] = None


def find_backup(backup_dir: Path, db_name: str, max_age_hours: float, now: datetime) -> BackupResult:
    """THE dump this run rests on: with BACKUP_S3_BUCKET set, the newest local dump of `db_name` whose B2 copy has
    the same byte size (a dump B2 does not hold yet — in flight, or its upload still to come — is skipped with a
    WARNING; one that cannot be verified refuses); without a bucket, the newest local dump. Its name stamp must be
    at most `max_age_hours` before `now` (the real clock, never --as-of) and not after it. Nothing is ever taken,
    uploaded or deleted here."""
    try:
        dumps = bp.local_dumps(backup_dir, db_name)
    except OSError as e:
        return BackupResult(False, f"cannot read the backup directory {backup_dir}: {type(e).__name__}: {e}")
    if not dumps:
        return BackupResult(False, f"no dump of {db_name} in {backup_dir}")
    bucket = os.environ.get("BACKUP_S3_BUCKET")
    if bucket:
        prefix = os.environ.get("BACKUP_S3_PREFIX", "postgres/")
        os.environ.setdefault("AWS_MAX_ATTEMPTS", "2")  # a dead B2 must answer inside the deadline, not retry past it
        try:
            s3 = bp.make_s3_client(os.environ.get("BACKUP_S3_ENDPOINT_URL"))
        except Exception as e:  # noqa: BLE001 - no boto3, bad credentials or config: nothing can be verified
            return BackupResult(False, f"could not create the S3 client: {type(e).__name__}: {e}")
        chosen = None
        for stamp, path in dumps:
            try:
                size = path.stat().st_size
            except OSError as e:
                return BackupResult(False, f"cannot stat {path}: {e}")
            state, detail = bp.check_remote_copy(s3, bucket, bp.s3_key_for(prefix, path.name), size)
            if state == bp.MISSING:
                logger.warning(
                    "BACKUP %s has no B2 copy yet (%s) — in flight or not uploaded; trying the next older dump",
                    path.name,
                    detail,
                )
                continue
            if state != bp.VERIFIED:
                return BackupResult(False, f"the B2 copy of {path.name} is not verified: {detail}")
            chosen = (stamp, path, f"B2 copy verified ({detail})")
            break
        if chosen is None:
            return BackupResult(False, f"none of the {len(dumps)} local dump(s) of {db_name} is in B2")
    else:
        chosen = (dumps[0][0], dumps[0][1], "no BACKUP_S3_BUCKET: the newest local dump")
    stamp, path, how = chosen
    if stamp > now:
        return BackupResult(False, f"{path.name} is stamped after the clock ({now.isoformat()}): not trusted")
    age_hours = (now - stamp).total_seconds() / 3600
    if age_hours > max_age_hours:
        return BackupResult(False, f"{path.name} is {age_hours:.1f} h old, over the {max_age_hours:g} h limit")
    return BackupResult(True, f"{path.name}, {age_hours:.1f} h old, {how}", stamp, path)


def check_backup(backup_dir: Path, db_name: str, max_age_hours: float, now: Optional[datetime] = None) -> BackupResult:
    """find_backup under a hard deadline: a B2 call that hangs ends as a refusal (exit 4) long before the DAG's
    300 s kill, which would show only as 124. The worker is a daemon thread; a hung one dies with the process."""
    now = now or datetime.now(timezone.utc)
    box: dict[str, Any] = {}

    def work() -> None:
        try:
            box["result"] = find_backup(backup_dir, db_name, max_age_hours, now)
        except Exception as e:  # noqa: BLE001 - reported as the refusal's reason
            box["error"] = f"{type(e).__name__}: {e}"

    worker = threading.Thread(target=work, name="backup-check", daemon=True)
    worker.start()
    worker.join(BACKUP_CHECK_DEADLINE_SECONDS)
    if worker.is_alive():
        return BackupResult(False, f"the backup check did not answer within {BACKUP_CHECK_DEADLINE_SECONDS} s")
    if "error" in box:
        return BackupResult(False, f"the backup check failed: {box['error']}")
    return box["result"]


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _kickoff(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def row_line(p: Planned) -> str:
    f, d = p.facts, p.decision
    status = f.status if f.status is not None else "no-status"
    line = f"ROW {f.id} {f.home} v {f.away} {_kickoff(f.match_date)} {status} -> {d.action} {d.reason}"
    if d.reason == REASON_ACKED:
        line += f" ({p.classified.reason})"
    if d.twin_id:
        line += f" twin={d.twin_id}"
    return line


def log_plan(plan: list[Planned]) -> None:
    for p in plan:
        if p.decision.action == ANOMALY:
            logger.error("%s — %s", row_line(p), remedy(p))
        else:
            logger.info("%s", row_line(p))
        if p.decision.action == RETIRE:
            twin = next((t for t in p.facts.twins if t.id == p.decision.twin_id), None)
            held = p.facts.odds + p.facts.snapshots
            if held and twin is not None and twin.odds + twin.snapshots == 0:
                logger.warning(
                    "ROW %s prices_only_on_duplicate odds=%d snapshots=%d (twin %s holds none; they stay on the "
                    "retired row)",
                    p.facts.id,
                    p.facts.odds,
                    p.facts.snapshots,
                    twin.id,
                )
    logger.info("%s", plan_line(summarize(plan)))


def held_days(p: Planned, as_of: datetime, stale_after_hours: int) -> int:
    """Whole days the row has been a candidate: since kickoff + the floor."""
    return max(0, (as_of - (p.facts.match_date + timedelta(hours=stale_after_hours))).days)


def page_text(
    code: int, apply: bool, cause: str, plan: list[Planned], as_of: Optional[datetime], stale_after_hours: int
) -> str:
    """The Telegram text for a non-zero exit. Exit 3: the PLAN line and every anomaly, newest kickoff first (a new
    one is then never cut off by the length limit); any other code: one sentence naming the cause. The id is the
    short one: the full id an ack needs is on the row's ROW line in the task log (or a dry run)."""
    head = f"{TOOL} exit {code} ({'apply' if apply else 'dry run'})"
    if code != EXIT_ANOMALY or as_of is None:
        return f"{head}: {cause}"
    lines = [f"{head}: anomalies held", plan_line(summarize(plan))]
    for p in sorted(anomalies_of(plan), key=lambda p: (p.facts.match_date, p.facts.id), reverse=True):
        f = p.facts
        lines.append(
            f"- {f.id[:8]} {f.home} v {f.away} {_kickoff(f.match_date)} {p.decision.reason}, held "
            f"{held_days(p, as_of, stale_after_hours)} days: {remedy(p)}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


@dataclass
class Options:
    apply: bool = False
    stale_after_hours: int = DEFAULT_STALE_AFTER_HOURS
    twin_window_hours: int = DEFAULT_TWIN_WINDOW_HOURS
    as_of: Optional[datetime] = None
    max_deletes_per_card: int = DEFAULT_MAX_DELETES_PER_CARD
    max_deletes: int = DEFAULT_MAX_DELETES
    max_retires: int = DEFAULT_MAX_RETIRES
    backup_dir: Path = Path("/app/backups")
    max_backup_age_hours: float = DEFAULT_MAX_BACKUP_AGE_HOURS


@dataclass
class Outcome:
    code: int
    cause: str = ""  # one sentence, for every non-zero code
    plan: list[Planned] = field(default_factory=list)
    as_of: Optional[datetime] = None
    deleted: int = 0
    retired: int = 0
    archive: Optional[Path] = None


BUSY_PGCODES = frozenset({"40001", "40P01", "55P03"})  # serialization failure, deadlock, lock timeout
BUSY = "busy / changed since plan; nothing written; the next run retries"
PLAN_BUSY_PGCODES = frozenset({"55P03", "57014"})  # lock timeout, statement timeout (query_canceled)


def _first_line(e: BaseException) -> str:
    return (str(e).strip().splitlines() or [type(e).__name__])[0]


def _set_timeouts(cur) -> None:
    """Bound every lock wait and every statement of the current transaction, the plan's read as much as the
    write: a migration or a VACUUM FULL holding matches must end the run as exit 1 with its line and its page,
    not leave it waiting until the DAG's `timeout 300` kills it without a word (or, run by hand, for ever)."""
    cur.execute("SET LOCAL lock_timeout = %s", (LOCK_TIMEOUT,))
    cur.execute("SET LOCAL statement_timeout = %s", (STATEMENT_TIMEOUT,))


def _rollback(conn) -> None:
    """ROLLBACK on the way to reporting a failure. A connection that is already gone (the server restarted, the
    backend was killed) makes rollback() itself raise; that must not replace the failure being reported or skip
    what follows it (the cause line, the archive's rename). Nothing is lost by going on: a transaction whose
    connection is gone before COMMIT was sent is rolled back by the server."""
    try:
        conn.rollback()
    except psycopg2.Error as e:
        logger.error(
            "ROLLBACK itself failed (%s: %s): the connection is gone, and the server rolls back a transaction "
            "whose connection is lost",
            type(e).__name__,
            _first_line(e),
        )


def _write_transaction(
    conn,
    cur,
    opts: Options,
    plan: list[Planned],
    as_of: datetime,
    acks: dict[str, Ack],
    dump_stamp: datetime,
    archive: ArchiveFile,
) -> tuple[int, int]:
    """Everything between BEGIN and COMMIT. Raises on any refusal; the caller rolls back."""
    writes = writes_of(plan)
    ids = sorted(p.facts.id for p in writes)
    cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
    _set_timeouts(cur)
    # The first query, so the snapshot is taken with the rows already ours. By id, no join: a join would lock the
    # league row too and stall every MMA insert behind this transaction.
    cur.execute(LOCK_ROWS_SQL, (ids,))
    locked = sorted(r["id"] for r in cur.fetchall())
    twin_ids = sorted({p.decision.twin_id for p in writes if p.decision.action == RETIRE and p.decision.twin_id})
    if twin_ids:
        cur.execute(LOCK_TWINS_SQL, (twin_ids,))
        cur.fetchall()
    current = apply_soak(
        plan_rows(load_facts(cur, as_of, opts.stale_after_hours, opts.twin_window_hours), acks), dump_stamp
    )
    want, got = write_signature(plan), write_signature(current)
    if locked != ids or want != got:
        changed = sorted(i for i in set(want) | set(got) if want.get(i) != got.get(i)) or sorted(set(ids) - set(locked))
        raise DriftError(f"row(s) {', '.join(changed)} are not as the plan saw them")
    writes = writes_of(current)
    deletes, retires = writes_of(current, DELETE), writes_of(current, RETIRE)
    delete_ids = sorted(p.facts.id for p in deletes)
    before = read_counts(cur)
    reach = delete_reach(load_foreign_keys(cur))
    check_catalog(cur, reach, delete_ids)
    archived = write_archive(cur, archive, writes, reach)
    present = {"matches": len(writes), **(reach_counts(cur, reach.cascades, delete_ids) if delete_ids else {})}
    if archived != present:
        raise GuardError(f"the archive holds {archived}, the rows under the lock are {present}")
    logger.info("Archive written before any write: %s rows=%d", archive.pending, archive.rows)

    deleted = run_delete(cur, deletes, as_of, opts.stale_after_hours)
    if deleted != delete_ids:
        raise GuardError(
            f"the DELETE removed {len(deleted)} row(s), the plan deletes {len(delete_ids)}: "
            f"{sorted(set(delete_ids) ^ set(deleted))} — a guard refused"
        )
    for p in sorted(retires, key=lambda p: p.facts.id):
        labelled = run_retire(cur, p, as_of, opts.stale_after_hours, opts.twin_window_hours)
        if labelled != [p.facts.id]:
            raise GuardError(f"the RETIRE of {p.facts.id} touched {len(labelled)} row(s), expected 1 — a guard refused")
    check_gates(before, read_counts(cur), len(delete_ids))
    if delete_ids:
        left = still_referenced(cur, reach, delete_ids)
        if left:
            raise GuardError(f"rows still hold a deleted id after the DELETE: {left}")
    return len(delete_ids), len(retires)


def run(
    conn,
    opts: Options,
    acks: Optional[dict[str, Ack]] = None,
    *,
    before_write: Optional[Callable[[], None]] = None,
) -> Outcome:
    """Plan, and with opts.apply write. `before_write` is called after the preconditions and before the write
    transaction begins (tests change the database between the plan and the lock)."""
    acks = acks or {}
    mode = "apply" if opts.apply else "dry-run"
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        # 1. the plan, in a READ ONLY snapshot
        try:
            cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            _set_timeouts(cur)
            cur.execute("SELECT now() AS now, current_database() AS db")
            head = cur.fetchone()
            as_of = opts.as_of or head["now"]
            db_name = head["db"]
            facts = load_facts(cur, as_of, opts.stale_after_hours, opts.twin_window_hours)
        except psycopg2.Error as e:
            _rollback(conn)
            why = _first_line(e)
            if e.pgcode in PLAN_BUSY_PGCODES:
                why += " (the database is busy: a table lock or a slow statement; the next run retries)"
            logger.error("ERROR: reading the plan failed (%s) — nothing written", why)
            return Outcome(exit_code(error=True), f"reading the plan failed: {why}")
        conn.rollback()  # the plan transaction ends here, before any network I/O
        plan = plan_rows(facts, acks)
        logger.info(
            "AS_OF %s stale_after_hours=%d twin_window_hours=%d mode=%s",
            as_of.isoformat(),
            opts.stale_after_hours,
            opts.twin_window_hours,
            mode,
        )
        log_plan(plan)
        for sentence in stale_acks(plan, acks):
            logger.warning("STALE ACK %s: correct or remove its line in the ack list", sentence)
        has_anomaly = bool(anomalies_of(plan))
        over = check_caps(plan, opts.max_deletes_per_card, opts.max_deletes, opts.max_retires)
        if over:
            for sentence in over:
                logger.error(
                    "OVER CAP %s — nothing of either kind is written; review the plan; run once by hand with the "
                    "cap raised",
                    sentence,
                )
            return Outcome(exit_code(over_cap=True), "over a cap: " + "; ".join(over), plan, as_of)

        # 2. the dry run: the backup check for information, then done
        if not opts.apply:
            backup = check_backup(opts.backup_dir, db_name, opts.max_backup_age_hours)
            if backup.ok and backup.stamp is not None:
                logger.info("BACKUP ok: %s", backup.detail)
                soaked = apply_soak(plan, backup.stamp)
                if soaked != plan:
                    plan = soaked
                    for p in plan:
                        if p.decision.action == WAIT:
                            logger.info("%s", row_line(p))
                    logger.info("%s (after the backup soak)", plan_line(summarize(plan)))
            else:
                logger.warning("BACKUP would refuse: %s", backup.detail)
            logger.info("DRY-RUN: nothing written")
            return Outcome(exit_code(anomalies=has_anomaly), _anomaly_cause(plan), plan, as_of)

        # 3. apply: nothing to write, or the backup precondition and the soak
        if not writes_of(plan):
            logger.info("DONE deleted=0 retired=0 (nothing to write)")
            return Outcome(exit_code(anomalies=has_anomaly), _anomaly_cause(plan), plan, as_of)
        backup = check_backup(opts.backup_dir, db_name, opts.max_backup_age_hours)
        if not backup.ok or backup.stamp is None:
            logger.error("BACKUP refused: %s — nothing written (exit %d)", backup.detail, EXIT_BACKUP)
            return Outcome(exit_code(backup_failed=True), f"backup precondition: {backup.detail}", plan, as_of)
        logger.info("BACKUP ok: %s", backup.detail)
        soaked = apply_soak(plan, backup.stamp)
        if soaked != plan:
            plan = soaked
            for p in plan:
                if p.decision.action == WAIT:
                    logger.info("%s", row_line(p))
            logger.info("%s (after the backup soak)", plan_line(summarize(plan)))
        if not writes_of(plan):
            logger.info("DONE deleted=0 retired=0 (every planned write waits for the next backup)")
            return Outcome(exit_code(anomalies=has_anomaly), _anomaly_cause(plan), plan, as_of)
        if before_write is not None:
            before_write()

        # 4. the write transaction
        archive = ArchiveFile(archive_path(opts.backup_dir))
        try:
            deleted, retired = _write_transaction(conn, cur, opts, plan, as_of, acks, backup.stamp, archive)
        except Exception as e:  # noqa: BLE001 - every failure here means: roll back, say why, exit 1
            _rollback(conn)  # COMMIT was never sent on this path: whatever happened, nothing is committed
            if isinstance(e, psycopg2.Error) and e.pgcode in BUSY_PGCODES:
                cause = f"{BUSY} ({_first_line(e)})"
            elif isinstance(e, DriftError):
                cause = f"changed since plan: {e}; nothing written; the next run retries"
            elif isinstance(e, (GuardError, psycopg2.Error, OSError)):
                cause = f"{type(e).__name__}: {_first_line(e)}"
            else:
                logger.exception("unexpected error inside the write transaction")
                cause = f"unexpected {type(e).__name__}: {_first_line(e)}"
            logger.error("ROLLED BACK — nothing committed: %s", cause)
            try:
                left = archive.rollback()
            except OSError as rename_error:
                left = archive.pending
                logger.error("could not rename the rolled-back archive %s: %s", archive.pending, rename_error)
            if left is not None:
                logger.error("ARCHIVE of the rolled-back attempt: %s (nothing it lists was written)", left)
            return Outcome(exit_code(error=True), cause, plan, as_of, archive=left)
        # 5. commit, then the archive loses .pending
        try:
            conn.commit()
        except psycopg2.Error as e:
            cause = f"COMMIT failed ({_first_line(e)}): the outcome is unknown; {archive.pending} lists the rows"
            logger.error("%s — check whether they still exist", cause)
            return Outcome(exit_code(error=True), cause, plan, as_of, archive=archive.pending)
    try:
        final = archive.commit()
    except OSError as e:
        cause = f"committed, but the archive could not be renamed ({e}): {archive.pending} IS the reversal record"
        logger.error("%s", cause)
        return Outcome(exit_code(error=True), cause, plan, as_of, deleted, retired, archive.pending)
    logger.info("ARCHIVE %s rows=%d", final, archive.rows)
    logger.info("DONE deleted=%d retired=%d", deleted, retired)
    return Outcome(exit_code(anomalies=has_anomaly), _anomaly_cause(plan), plan, as_of, deleted, retired, final)


def _anomaly_cause(plan: list[Planned]) -> str:
    n = len(anomalies_of(plan))
    return f"{n} anomal{'y' if n == 1 else 'ies'} held" if n else ""


def notify(outcome: Outcome, apply: bool, stale_after_hours: int) -> None:
    """One best-effort plain-text page for a non-zero exit. It never changes the exit code: the sender logs a
    disabled channel at WARNING and a failed send at ERROR, and anything else is logged here."""
    if outcome.code == EXIT_OK:
        return
    text = page_text(outcome.code, apply, outcome.cause, outcome.plan, outcome.as_of, stale_after_hours)
    try:
        telegram_notify.send_plain_text(text)
    except Exception as e:  # noqa: BLE001 - a page must never turn into a different exit code
        logger.error("the Telegram page for exit %d could not be sent: %s: %s", outcome.code, type(e).__name__, e)


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):  # argparse would print usage and exit 2 without a word in the log or a page
        raise UnusableRequest(message)


def _as_of(value: str) -> datetime:
    try:
        ts = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise UnusableRequest(f"--as-of {value!r} is not an ISO-8601 timestamp") from exc
    if ts.tzinfo is None:
        raise UnusableRequest(f"--as-of {value!r} has no time zone")
    if ts > datetime.now(timezone.utc):
        # a later instant would reach rows younger than the results sweep's look-back
        raise UnusableRequest(f"--as-of {ts.isoformat()} is in the future")
    return ts


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = _Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--apply", action="store_true", help="Write (default: a read-only dry run).")
    p.add_argument("--database-url", default=os.environ.get("DATABASE_URL"))
    p.add_argument(
        "--stale-after-hours",
        type=int,
        default=DEFAULT_STALE_AFTER_HOURS,
        help=f"A row is stale this long after kickoff (default and minimum {MIN_STALE_AFTER_HOURS}).",
    )
    p.add_argument(
        "--twin-window-hours",
        type=int,
        default=DEFAULT_TWIN_WINDOW_HOURS,
        help=f"Max kickoff distance to a finished twin (default {DEFAULT_TWIN_WINDOW_HOURS}, allowed "
        f"{rsr.MIN_TWIN_WINDOW_HOURS}-{rsr.MAX_TWIN_WINDOW_HOURS}).",
    )
    p.add_argument(
        "--as-of", default=None, help="Measure staleness from this instant (zoned ISO-8601, not in the future)."
    )
    p.add_argument("--ack-list", type=Path, default=ACK_LIST_PATH, help="Reviewed CSV: match_id, reason, evidence.")
    p.add_argument("--max-deletes-per-card", type=int, default=DEFAULT_MAX_DELETES_PER_CARD)
    p.add_argument("--max-deletes", type=int, default=DEFAULT_MAX_DELETES)
    p.add_argument("--max-retires", type=int, default=DEFAULT_MAX_RETIRES)
    p.add_argument(
        "--backup-dir",
        type=Path,
        default=Path(os.environ.get("BACKUP_LOCAL_DIR", "/app/backups")),
        help="Where backup_postgres.py keeps its dumps; the archive is written here too.",
    )
    p.add_argument("--max-backup-age-hours", type=float, default=DEFAULT_MAX_BACKUP_AGE_HOURS)
    args = p.parse_args(argv)
    if args.stale_after_hours < MIN_STALE_AFTER_HOURS:
        raise UnusableRequest(f"--stale-after-hours must be >= {MIN_STALE_AFTER_HOURS} (the results sweep's look-back)")
    if not rsr.MIN_TWIN_WINDOW_HOURS <= args.twin_window_hours <= rsr.MAX_TWIN_WINDOW_HOURS:
        raise UnusableRequest(
            f"--twin-window-hours must be in [{rsr.MIN_TWIN_WINDOW_HOURS}, {rsr.MAX_TWIN_WINDOW_HOURS}]"
        )
    for flag in ("max_deletes_per_card", "max_deletes", "max_retires"):
        if getattr(args, flag) < 0:
            raise UnusableRequest(f"--{flag.replace('_', '-')} must be >= 0")
    if not args.max_backup_age_hours > 0:
        raise UnusableRequest("--max-backup-age-hours must be > 0")
    args.as_of = _as_of(args.as_of) if args.as_of else None
    if not args.database_url:
        raise UnusableRequest("no database url: set DATABASE_URL or pass --database-url")
    return args


def options_from(args: argparse.Namespace) -> Options:
    return Options(
        apply=args.apply,
        stale_after_hours=args.stale_after_hours,
        twin_window_hours=args.twin_window_hours,
        as_of=args.as_of,
        max_deletes_per_card=args.max_deletes_per_card,
        max_deletes=args.max_deletes,
        max_retires=args.max_retires,
        backup_dir=args.backup_dir,
        max_backup_age_hours=args.max_backup_age_hours,
    )


def main(argv: Optional[list[str]] = None) -> int:
    apply = "--apply" in (sys.argv[1:] if argv is None else argv)
    try:
        args = parse_args(argv)
    except UnusableRequest as e:
        logger.error("REFUSED (exit %d): %s — nothing read or written", EXIT_REFUSED, e)
        outcome = Outcome(EXIT_REFUSED, f"unusable request: {e}")
        notify(outcome, apply, DEFAULT_STALE_AFTER_HOURS)
        return outcome.code
    opts = options_from(args)
    outcome = _main_run(args, opts)
    notify(outcome, opts.apply, opts.stale_after_hours)
    return outcome.code


def _main_run(args: argparse.Namespace, opts: Options) -> Outcome:
    try:
        acks = load_acks(args.ack_list)
    except (AckListError, OSError) as e:
        logger.error("ERROR: the ack list is unusable (%s) — nothing read or written", e)
        return Outcome(exit_code(error=True), f"the ack list is unusable: {e}")
    try:
        conn = psycopg2.connect(args.database_url)
    except psycopg2.Error as e:
        logger.error("ERROR: cannot connect to the database (%s)", _first_line(e))
        return Outcome(exit_code(error=True), f"cannot connect to the database: {_first_line(e)}")
    try:
        return run(conn, opts, acks)
    except Exception as e:  # noqa: BLE001 - logged with its traceback, paged, and exit 1
        logger.exception("ERROR: the run failed")
        return Outcome(exit_code(error=True), f"the run failed: {type(e).__name__}: {_first_line(e)}")
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
