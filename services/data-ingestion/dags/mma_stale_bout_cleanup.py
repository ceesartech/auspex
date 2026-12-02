"""Daily clean-up of stale MMA (UFC) bouts (OPERATIONS.md "MMA stale bouts").

One task runs scripts/mma_stale_bout_cleanup.py in the api container (it has
the database, the B2 credentials and /app/backups; the scheduler has none of
them). The tool's docstring has the rules; in short it DELETEs a cancelled
bout only on ESPN's own dropped-from-card proof, RETIREs by label a duplicate
of a finished bout that a settled rec pins, and reports everything else.

REPORT-ONLY UNTIL APPROVED. `APPLY_ENABLED = False` below makes the task run
the tool's dry run: it reads, classifies, logs the plan (the ROW and PLAN
lines) and checks the backup, and writes nothing. Flipping the constant to
True is the only change that lets it write; that two-line commit (this
constant and COMMITTED_APPLY_ENABLED in the test beside this DAG, which pins
the committed value: either line alone fails CI, and nothing deploys) is the
user's decision after seeing the first prod plan (OPERATIONS.md has the
steps).

A red task is the alert, in both modes: the tool exits 3 while a row needs a
person (after committing the safe writes), 2 over a cap, 1 on an error or a
row that changed under it, and (only with --apply and a write planned) 4 when
the backup precondition fails. The dry run makes the same backup check for
information only: a failure is a `BACKUP would refuse: ...` WARNING in the
task log and changes neither the exit code nor the page. The tool sends its
own Telegram page saying which and why; notify_failure sends Airflow's.

* 07:40 UTC, off the pipeline's 15-minute tick: after the 02:00 backup (the
  tool refuses to write unless a dump at most 30 h old is verified, and never
  takes one), the Sunday 04:00 retrain's api restart (which would kill the
  exec) and the 05:00 / 05:15 maintenance. A card in progress does not
  matter: the tool only reads rows at least 96 h past kickoff.
* retries 0: every exit is deterministic for the same data, so a retry would
  only page twice; the next day's run is the retry.
* `timeout 300` INSIDE the container: execution_timeout only kills the
  host-side compose client, and a killed `docker exec` client does not stop
  the exec'd process. The tool bounds its own B2 call (60 s) and, in the
  plan's read as in the write, every lock wait (10 s) and every statement
  (60 s); each of those ends inside the tool (exit 4 or 1 with its page; in a
  dry run the B2 bound ends as the `BACKUP would refuse` WARNING). So 124 (the
  timeout fired) means something else is stuck.
* is_paused_upon_creation False: new DAGs start paused on this deployment,
  and a paused clean-up is a silent failure.
* THE FIRST RUN IS AT DEPLOY, NOT AT 07:40. With catchup False and a
  start_date already past, Airflow 3.3's cron trigger timetable gives a new
  DAG its first run for the most recent 07:40 gone by, which is due at once:
  the run (and, while an anomaly stands, its two pages) starts minutes after
  the dag-processor first parses this file, at whatever hour that is. Live on
  creation is what makes it so, and a paused clean-up would be worse. In
  report-only mode that run is a dry run. If it lands while the same deploy
  is recreating the api container it fails with 137 or docker's own exit 1,
  and with retries 0 the next attempt is the next 07:40: re-trigger it or
  wait. The same holds wherever the DAG's row is new (a reset Airflow
  metadata database), apply enabled or not; the tool's backup and soak
  preconditions apply to that run as to any other.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG
from alerting import notify_failure  # shared Telegram failure alerting

# False: the daily task is a dry run. True: it runs with --apply. See the docstring before changing it (and change
# COMMITTED_APPLY_ENABLED in tests/unit/test_mma_stale_bout_cleanup_dag.py in the same commit).
APPLY_ENABLED = False

DOCKER_EXEC = "docker compose -f /opt/auspex/docker-compose.yml exec -T api"
TOOL_TIMEOUT_SECONDS = 300
SCRIPT = "/app/scripts/mma_stale_bout_cleanup.py"


def cleanup_command(apply_enabled: bool) -> str:
    """The task's command: the tool's dry run, or with apply_enabled the same command plus --apply. No other flag:
    the tool's defaults (the 96 h floor, the caps, the committed ack list, the backup directory) are the policy."""
    command = f"{DOCKER_EXEC} timeout {TOOL_TIMEOUT_SECONDS} python {SCRIPT}"
    return f"{command} --apply" if apply_enabled else command


default_args = {
    "owner": "auspex",
    "on_failure_callback": notify_failure,
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 0,
    "retry_delay": timedelta(minutes=10),
}

with DAG(
    dag_id="mma_stale_bout_cleanup",
    description="Daily: clear stale MMA bouts (a dry run until APPLY_ENABLED is flipped)",
    default_args=default_args,
    start_date=datetime(2026, 11, 1),
    schedule="40 7 * * *",  # 07:40 UTC daily, off the 15-minute tick (why: the docstring)
    catchup=False,
    max_active_runs=1,
    # New DAGs start paused on this deployment (core.dags_are_paused_at_creation
    # =True). A paused clean-up reports nothing, which reads as "nothing to do".
    is_paused_upon_creation=False,
    tags=["auspex", "maintenance", "mma"],
) as dag:

    clean_stale_mma_bouts = BashOperator(
        task_id="clean_stale_mma_bouts",
        bash_command=cleanup_command(APPLY_ENABLED),
        execution_timeout=timedelta(minutes=10),
    )
