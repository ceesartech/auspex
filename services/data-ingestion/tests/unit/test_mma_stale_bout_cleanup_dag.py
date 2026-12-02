"""Tests for dags/mma_stale_bout_cleanup.py, the daily clean-up of stale MMA
bouts.

Airflow is not installed in the test environment, so the names the DAG file
imports are stubbed and the file is executed as the dag-processor would
(the loader of test_disk_maintenance_dags.py). Pinned: the daily off-tick
schedule, live on creation, one run at a time, no retry; one task whose
command is cleanup_command(APPLY_ENABLED) — the tool's dry run in the api
container under `timeout 300`, and with apply enabled the same command plus
--apply; the committed constant is COMMITTED_APPLY_ENABLED below (False:
report-only), so enabling apply is a two-line commit; both commands are
valid bash and pass only flags the script defines; the kwargs are the names
and types Airflow takes (the stubs accept anything, so they are compared
with disk_maintenance's, which runs on prod); and the tool's own time bounds
fit inside the container timeout.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
import types
from datetime import datetime, timedelta
from pathlib import Path

import pytest

DAGS = Path(__file__).resolve().parents[2] / "dags"
REPO = Path(__file__).resolve().parents[4]
SCRIPT = REPO / "scripts" / "mma_stale_bout_cleanup.py"
DRY_RUN = (
    "docker compose -f /opt/auspex/docker-compose.yml exec -T api timeout 300 python "
    "/app/scripts/mma_stale_bout_cleanup.py"
)
# The committed value of the DAG's APPLY_ENABLED. Enabling apply is a two-line commit: that constant and this one
# (OPERATIONS.md, "MMA stale bouts" > "Enable apply"). Either line alone fails the pin below.
COMMITTED_APPLY_ENABLED = False


class FakeDAG:
    current = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.tasks = []

    def __enter__(self):
        FakeDAG.current = self
        return self

    def __exit__(self, *exc):
        FakeDAG.current = None
        return False


class FakeBashOperator:
    def __init__(self, task_id, bash_command, **kwargs):
        self.task_id = task_id
        self.bash_command = bash_command
        self.kwargs = kwargs
        self.downstream = []
        FakeDAG.current.tasks.append(self)

    def __rshift__(self, other):
        self.downstream.append(other)
        return other


def load(monkeypatch, name):
    names = [
        "airflow",
        "airflow.sdk",
        "airflow.providers",
        "airflow.providers.standard",
        "airflow.providers.standard.operators",
        "airflow.providers.standard.operators.bash",
        "alerting",
    ]
    mods = {n: types.ModuleType(n) for n in names}
    mods["airflow.sdk"].DAG = FakeDAG
    mods["airflow.providers.standard.operators.bash"].BashOperator = FakeBashOperator
    mods["alerting"].notify_failure = lambda context: None
    for n, mod in mods.items():
        monkeypatch.setitem(sys.modules, n, mod)
    spec = importlib.util.spec_from_file_location(name, DAGS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def cleanup(monkeypatch):
    return load(monkeypatch, "mma_stale_bout_cleanup")


@pytest.fixture
def disk(monkeypatch):
    return load(monkeypatch, "disk_maintenance")


def the_task(mod):
    (task,) = mod.dag.tasks
    return task


# ---------------------------------------------------------------- DAG shape


def test_the_dag_is_daily_off_the_tick_live_and_never_retried(cleanup):
    kw = cleanup.dag.kwargs
    assert kw["dag_id"] == "mma_stale_bout_cleanup"
    assert kw["schedule"] == "40 7 * * *"
    assert kw["start_date"] == datetime(2026, 11, 1)
    assert kw["catchup"] is False and kw["max_active_runs"] == 1
    assert kw["is_paused_upon_creation"] is False  # a paused clean-up is a silent failure
    assert kw["default_args"]["on_failure_callback"] is sys.modules["alerting"].notify_failure
    assert kw["default_args"]["retries"] == 0  # every exit is deterministic: a retry only pages twice
    minute, hour, *rest = kw["schedule"].split()
    assert int(minute) % 15 != 0  # never on the 15-minute pipeline's tick
    assert int(hour) >= 6 and rest == ["*", "*", "*"]  # after the 02:00 backup, the 04:00 retrain, 05:15 maintenance


def test_one_task_runs_the_command_for_the_committed_switch(cleanup):
    task = the_task(cleanup)
    assert task.task_id == "clean_stale_mma_bouts" and task.downstream == []
    assert task.bash_command == cleanup.cleanup_command(cleanup.APPLY_ENABLED)


def test_the_committed_switch_is_the_one_pinned_here(cleanup):
    # The flip to True is the user's decision after seeing the first prod plan (OPERATIONS.md, "MMA stale
    # bouts"): change the constant in the DAG and COMMITTED_APPLY_ENABLED above in the same commit.
    assert cleanup.APPLY_ENABLED is COMMITTED_APPLY_ENABLED
    flags = " --apply" if COMMITTED_APPLY_ENABLED else ""
    command = the_task(cleanup).bash_command
    assert command == cleanup.cleanup_command(COMMITTED_APPLY_ENABLED) == DRY_RUN + flags
    assert command.split("mma_stale_bout_cleanup.py", 1)[1] == flags  # report-only: no flag at all


def test_apply_enabled_adds_only_the_apply_flag(cleanup):
    enabled = cleanup.cleanup_command(True)
    assert enabled == DRY_RUN + " --apply" and enabled.endswith(" --apply")
    assert enabled == cleanup.cleanup_command(False) + " --apply"


@pytest.mark.parametrize("apply_enabled", [False, True])
def test_the_command_is_valid_bash_and_not_a_template(cleanup, apply_enabled):
    command = cleanup.cleanup_command(apply_enabled)
    subprocess.run(["bash", "-n", "-c", command], check=True)
    assert "{{" not in command and "{%" not in command  # BashOperator templates its command
    assert not command.endswith((".sh", ".bash"))  # ... and would read such a suffix as a template file


@pytest.mark.parametrize("apply_enabled", [False, True])
def test_every_flag_the_command_passes_is_one_the_script_defines(cleanup, apply_enabled):
    source = SCRIPT.read_text(encoding="utf-8")
    tail = cleanup.cleanup_command(apply_enabled).split("mma_stale_bout_cleanup.py", 1)[1]
    flags = {tok for tok in tail.split() if tok.startswith("--")}
    assert flags == ({"--apply"} if apply_enabled else set())
    for flag in flags:
        assert f'"{flag}"' in source, flag


def test_the_command_runs_the_script_that_exists_in_the_api_container(cleanup):
    command = cleanup.cleanup_command(False)
    assert command.startswith("docker compose -f /opt/auspex/docker-compose.yml exec -T api ")  # -T: no TTY in a task
    assert " python /app/scripts/mma_stale_bout_cleanup.py" in command and SCRIPT.is_file()  # ./scripts:/app/scripts


# ---------------------------------------------------------------- kwargs Airflow will take


def test_the_kwargs_are_the_ones_a_dag_that_runs_on_prod_uses(cleanup, disk):
    # The stubs accept any keyword, so a typo would only fail at parse time on prod, where a DAG that does not
    # import raises no alert. disk_maintenance is live there: the same names, the same types.
    assert set(cleanup.dag.kwargs) == set(disk.dag.kwargs)
    for key, value in disk.dag.kwargs.items():
        assert type(cleanup.dag.kwargs[key]) is type(value), key
    assert set(cleanup.default_args) == set(disk.default_args)
    # (each loaded DAG file gets its own stub of notify_failure; the callback is pinned in the shape test)
    same = set(disk.default_args) - {"on_failure_callback", "retries"}
    assert {k: cleanup.default_args[k] for k in same} == {k: disk.default_args[k] for k in same}
    assert (cleanup.default_args["retries"], disk.default_args["retries"]) == (0, 1)
    assert set(the_task(cleanup).kwargs) == {"execution_timeout"} == set(disk.dag.tasks[0].kwargs)


def test_the_docs_say_what_a_failing_backup_check_looks_like_in_report_only_mode(cleanup):
    # The dry run reports a failing backup precondition at WARNING and exits 0 or 3, never 4
    # (tests/unit/test_mma_stale_bout_cleanup_pg.py::_refused); the DAG ships in that mode.
    assert "BACKUP would refuse" in cleanup.__doc__
    assert "BACKUP would refuse" in (REPO / "OPERATIONS.md").read_text(encoding="utf-8")


def _check_it_ran() -> str:
    text = (REPO / "OPERATIONS.md").read_text(encoding="utf-8")
    start = text.index("### Check it ran")
    return text[start : text.index("\n### ", start + 1)]


def test_the_runbook_names_the_is_paused_value_airflow_33_prints():
    body = _check_it_ran()
    assert '"is_paused": false' not in body  # the CLI prints every scalar as a string
    assert '"is_paused": "False"' in body


def test_the_runbook_gives_the_pause_and_unpause_commands():
    body = _check_it_ran()
    for verb in ("pause", "unpause"):
        assert f"docker compose exec -T airflow-scheduler airflow dags {verb} -y mma_stale_bout_cleanup" in body


def test_the_timeouts_nest(cleanup):
    execution_timeout = the_task(cleanup).kwargs["execution_timeout"]
    assert isinstance(execution_timeout, timedelta) and execution_timeout == timedelta(minutes=10)
    assert isinstance(cleanup.dag.kwargs["start_date"], datetime) and isinstance(cleanup.dag.kwargs["schedule"], str)
    assert isinstance(cleanup.default_args["retries"], int)
    assert (
        cleanup.TOOL_TIMEOUT_SECONDS == 300
        and f" timeout {cleanup.TOOL_TIMEOUT_SECONDS} " in cleanup.cleanup_command(True)
    )
    # the in-container timeout fires before Airflow gives up on the task ...
    assert timedelta(seconds=cleanup.TOOL_TIMEOUT_SECONDS) < execution_timeout
    # ... and the tool's own bounds (its B2 call, its lock wait, one statement) end well before that timeout
    source = SCRIPT.read_text(encoding="utf-8")
    deadline = int(re.search(r"^BACKUP_CHECK_DEADLINE_SECONDS = (\d+)\b", source, re.M).group(1))
    lock = int(re.search(r'^LOCK_TIMEOUT = "(\d+)s"$', source, re.M).group(1))
    statement = int(re.search(r'^STATEMENT_TIMEOUT = "(\d+)s"$', source, re.M).group(1))
    assert deadline + lock + statement <= cleanup.TOOL_TIMEOUT_SECONDS / 2
