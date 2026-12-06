"""Pins the lottery DAG's live-on-creation state and task order. A fresh
Airflow metadata DB starts DAGs paused; the lottery must not go dormant
again silently."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

DAGS = Path(__file__).resolve().parents[2] / "dags"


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


def load(monkeypatch):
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
    spec = importlib.util.spec_from_file_location("lottery_pipeline", DAGS / "lottery_pipeline.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_lottery_dag_is_live_on_creation(monkeypatch):
    mod = load(monkeypatch)
    kw = mod.dag.kwargs
    assert kw["dag_id"] == "lottery_pipeline"
    assert kw["schedule"] == "0 13 * * *"
    assert kw["catchup"] is False and kw["max_active_runs"] == 1
    assert kw["is_paused_upon_creation"] is False


def test_lottery_task_order(monkeypatch):
    mod = load(monkeypatch)
    tasks = {t.task_id: t for t in mod.dag.tasks}
    assert list(tasks) == [
        "fetch_lottery_draws",
        "fetch_lottery_winners",
        "settle_lottery_lines",
        "generate_lottery_lines",
    ]
    assert tasks["fetch_lottery_draws"].downstream == [tasks["fetch_lottery_winners"]]
    assert tasks["fetch_lottery_winners"].downstream == [tasks["settle_lottery_lines"]]
    assert tasks["settle_lottery_lines"].downstream == [tasks["generate_lottery_lines"]]


def test_quarterly_fit_report_is_live_and_report_only(monkeypatch):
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
    spec = importlib.util.spec_from_file_location("lottery_fit_report", DAGS / "lottery_fit_report.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    kw = mod.dag.kwargs
    assert kw["dag_id"] == "lottery_fit_report"
    assert kw["schedule"] == "0 6 1 */3 *"
    assert kw["is_paused_upon_creation"] is False
    (task,) = mod.dag.tasks
    assert task.task_id == "fit_lottery_sales_popularity"
    assert task.bash_command.endswith("python /app/scripts/fit_lottery_sales_popularity.py")
