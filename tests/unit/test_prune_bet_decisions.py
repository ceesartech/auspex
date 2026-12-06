"""The bet_decisions retention guard: dry-run is the default, apply deletes in
committed batches, and accepted-bet rows are never touched unless explicitly
given a retention window."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load():
    name = "prune_bet_decisions_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "prune_bet_decisions.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pbd = _load()


class FakeCursor:
    def __init__(self, count=7, delete_batches=(2, 1)):
        self.count = count
        self.delete_batches = list(delete_batches)
        self.rowcount = 0
        self.deletes: list[tuple] = []
        self.counts = 0

    def execute(self, sql, params=None):
        flat = " ".join(str(sql).split())
        if "SELECT COUNT(*)" in flat:
            self.counts += 1
        elif flat.startswith("DELETE FROM bet_decisions"):
            self.deletes.append(params)
            self.rowcount = self.delete_batches.pop(0) if self.delete_batches else 0

    def fetchone(self):
        return (self.count,)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeConn:
    def __init__(self):
        self.commits = 0
        self.cur = FakeCursor()

    def cursor(self):
        return self.cur

    def commit(self):
        self.commits += 1


def _run(monkeypatch, **kwargs):
    conn = FakeConn()

    class CM:
        def __enter__(self):
            return conn

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(pbd.psycopg2, "connect", lambda url: CM())
    counts = pbd.run("postgresql://example/db", **kwargs)
    return counts, conn


def test_dry_run_counts_without_deleting(monkeypatch):
    counts, conn = _run(monkeypatch, pass_retention_days=180, apply=False)
    assert counts["pass"] == 7
    assert conn.cur.deletes == []
    assert conn.commits == 0


def test_apply_deletes_in_committed_batches(monkeypatch):
    counts, conn = _run(monkeypatch, pass_retention_days=180, batch_size=2, apply=True)
    assert counts["pass"] == 3  # 2 + 1, then rowcount < batch
    assert [params[2] for params in conn.cur.deletes] == [2, 2]
    assert conn.commits == 2  # one commit per delete batch, including the short final one


def test_accepted_bet_rows_are_kept_forever_by_default(monkeypatch):
    _counts, conn = _run(monkeypatch, pass_retention_days=180, apply=True)
    assert all(params[0] != "bet" for params in conn.cur.deletes)


def test_retention_windows_have_a_floor():
    with pytest.raises(ValueError, match="pass-retention-days"):
        pbd.run("postgresql://example/db", pass_retention_days=7)
    with pytest.raises(ValueError, match="bet-retention-days"):
        pbd.run("postgresql://example/db", bet_retention_days=30)
