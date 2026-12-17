"""Unit tests for optional MLflow SQLite backup in scripts/backup_postgres.py."""

from __future__ import annotations

import gzip
import importlib.util
import os
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

REPO = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 11, 3, 2, 0, 1, tzinfo=timezone.utc)
STAMP = "2026-11-03T020001Z"


def _load():
    spec = importlib.util.spec_from_file_location(
        "backup_postgres_mlflow_test", REPO / "scripts" / "backup_postgres.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bp = _load()


class FakeS3:
    def __init__(self, fail_on_key_substring: str | None = None):
        self.objects: dict[str, int] = {}
        self.uploads: list[str] = []
        self.heads: list[str] = []
        self.fail_on_key_substring = fail_on_key_substring

    def upload_file(self, path, bucket, key):
        assert bucket == "auspex-backups"
        if self.fail_on_key_substring and self.fail_on_key_substring in key:
            raise RuntimeError(f"simulated upload failure for {key}")
        self.uploads.append(key)
        self.objects[key] = Path(path).stat().st_size

    def head_object(self, Bucket, Key):
        assert Bucket == "auspex-backups"
        self.heads.append(Key)
        return {"ContentLength": self.objects[Key]}


def _create_sample_sqlite_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE experiments (experiment_id INTEGER PRIMARY KEY, name TEXT NOT NULL)")
    conn.execute("INSERT INTO experiments (experiment_id, name) VALUES (1, 'soccer_goals')")
    conn.execute("INSERT INTO experiments (experiment_id, name) VALUES (2, 'nhl_moneyline')")
    conn.commit()
    conn.close()


def test_backup_mlflow_sqlite_wal_committed_included_uncommitted_excluded(tmp_path):
    src_db = tmp_path / "mlflow.db"
    _create_sample_sqlite_db(src_db)
    out_gz = tmp_path / "backups" / f"mlflow-{STAMP}.sqlite.gz"
    out_gz.parent.mkdir(parents=True)

    # Open writer in WAL mode with autocheckpoint disabled, commit a row
    # so it lives in the -wal file while keeping the writer open.
    writer_conn = sqlite3.connect(str(src_db))
    writer_conn.execute("PRAGMA journal_mode=WAL")
    writer_conn.execute("PRAGMA wal_autocheckpoint=0")
    writer_conn.execute("INSERT INTO experiments (experiment_id, name) VALUES (3, 'committed_in_wal')")
    writer_conn.commit()

    # Open a second connection with an uncommitted insert.
    uncommitted_conn = sqlite3.connect(str(src_db))
    uncommitted_conn.execute("BEGIN")
    uncommitted_conn.execute("INSERT INTO experiments (experiment_id, name) VALUES (4, 'uncommitted')")

    try:
        bp.backup_mlflow_sqlite(src_db, out_gz)
    finally:
        uncommitted_conn.rollback()
        uncommitted_conn.close()
        writer_conn.close()

    assert out_gz.exists()
    restored_db = tmp_path / "restored.sqlite"
    with gzip.open(out_gz, "rb") as gz_in, restored_db.open("wb") as out_f:
        shutil.copyfileobj(gz_in, out_f)

    check_conn = sqlite3.connect(str(restored_db))
    rows = check_conn.execute("SELECT experiment_id, name FROM experiments ORDER BY experiment_id").fetchall()
    check_conn.close()
    assert rows == [(1, "soccer_goals"), (2, "nhl_moneyline"), (3, "committed_in_wal")]


def test_backup_mlflow_sqlite_atomic_cleanup_on_failure(tmp_path):
    src_db = tmp_path / "mlflow.db"
    _create_sample_sqlite_db(src_db)
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir(parents=True)
    out_gz = backup_dir / f"mlflow-{STAMP}.sqlite.gz"

    with patch.object(os, "replace", side_effect=OSError("simulated disk full")):
        with pytest.raises(OSError, match="simulated disk full"):
            bp.backup_mlflow_sqlite(src_db, out_gz)

    assert not out_gz.exists()
    assert list(backup_dir.iterdir()) == []


def test_backup_mlflow_sqlite_missing_source_raises_without_partial_output(tmp_path):
    out_gz = tmp_path / f"mlflow-{STAMP}.sqlite.gz"
    with pytest.raises(FileNotFoundError):
        bp.backup_mlflow_sqlite(tmp_path / "does_not_exist.db", out_gz)
    assert not out_gz.exists()


def test_main_noop_when_mlflow_db_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("BACKUP_MLFLOW_DB_PATH", raising=False)
    backup_dir = tmp_path / "backups"

    def fake_pg_dump(url, out_path):
        out_path.write_bytes(b"pg-dump-bytes")

    with patch.object(bp, "run_pg_dump", side_effect=fake_pg_dump):
        rc = bp.main(
            [
                "--database-url",
                "postgresql://user:pass@localhost:5432/betting_system",
                "--local-dir",
                str(backup_dir),
            ],
            now=NOW,
        )

    assert rc == 0
    files = {p.name for p in backup_dir.iterdir()}
    assert files == {f"betting_system-{STAMP}.dump"}


def test_main_backs_up_and_uploads_mlflow_db_when_configured(tmp_path, monkeypatch):
    src_db = tmp_path / "mlflow.db"
    _create_sample_sqlite_db(src_db)
    backup_dir = tmp_path / "backups"
    fake_s3 = FakeS3()

    def fake_pg_dump(url, out_path):
        out_path.write_bytes(b"pg-dump-bytes")

    with (
        patch.object(bp, "run_pg_dump", side_effect=fake_pg_dump),
        patch.object(bp, "make_s3_client", return_value=fake_s3),
    ):
        rc = bp.main(
            [
                "--database-url",
                "postgresql://user:pass@localhost:5432/betting_system",
                "--local-dir",
                str(backup_dir),
                "--s3-bucket",
                "auspex-backups",
                "--s3-prefix",
                "postgres/",
                "--mlflow-db",
                str(src_db),
            ],
            now=NOW,
        )

    assert rc == 0
    assert (backup_dir / f"betting_system-{STAMP}.dump").exists()
    assert (backup_dir / f"mlflow-{STAMP}.sqlite.gz").exists()
    assert fake_s3.uploads == [
        f"postgres/betting_system-{STAMP}.dump",
        f"mlflow/mlflow-{STAMP}.sqlite.gz",
    ]
    assert fake_s3.heads == [
        f"postgres/betting_system-{STAMP}.dump",
        f"mlflow/mlflow-{STAMP}.sqlite.gz",
    ]


def test_main_exits_5_when_mlflow_db_missing_but_postgres_uploads_and_rotates(tmp_path):
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir(parents=True)
    old_pg = backup_dir / "betting_system-2026-10-01T020001Z.dump"
    old_pg.write_bytes(b"old-pg-dump")

    fake_s3 = FakeS3()
    fake_s3.objects["postgres/betting_system-2026-10-01T020001Z.dump"] = old_pg.stat().st_size

    def fake_pg_dump(url, out_path):
        out_path.write_bytes(b"pg-dump-bytes")

    with (
        patch.object(bp, "run_pg_dump", side_effect=fake_pg_dump),
        patch.object(bp, "make_s3_client", return_value=fake_s3),
    ):
        rc = bp.main(
            [
                "--database-url",
                "postgresql://user:pass@localhost:5432/betting_system",
                "--local-dir",
                str(backup_dir),
                "--local-keep",
                "1",
                "--s3-bucket",
                "auspex-backups",
                "--mlflow-db",
                str(tmp_path / "missing.db"),
            ],
            now=NOW,
        )

    assert rc == 5
    assert not (backup_dir / f"mlflow-{STAMP}.sqlite.gz").exists()
    assert (backup_dir / f"betting_system-{STAMP}.dump").exists()
    assert not old_pg.exists()
    assert fake_s3.uploads == [f"postgres/betting_system-{STAMP}.dump"]


def test_main_exits_5_when_mlflow_s3_upload_fails(tmp_path):
    src_db = tmp_path / "mlflow.db"
    _create_sample_sqlite_db(src_db)
    backup_dir = tmp_path / "backups"
    fake_s3 = FakeS3(fail_on_key_substring="mlflow-")

    def fake_pg_dump(url, out_path):
        out_path.write_bytes(b"pg-dump-bytes")

    with (
        patch.object(bp, "run_pg_dump", side_effect=fake_pg_dump),
        patch.object(bp, "make_s3_client", return_value=fake_s3),
    ):
        rc = bp.main(
            [
                "--database-url",
                "postgresql://user:pass@localhost:5432/betting_system",
                "--local-dir",
                str(backup_dir),
                "--s3-bucket",
                "auspex-backups",
                "--mlflow-db",
                str(src_db),
            ],
            now=NOW,
        )

    assert rc == 5
    assert (backup_dir / f"mlflow-{STAMP}.sqlite.gz").exists()
    assert fake_s3.uploads == [f"postgres/betting_system-{STAMP}.dump"]


def test_main_rotates_mlflow_snapshots_against_mlflow_prefix(tmp_path):
    src_db = tmp_path / "mlflow.db"
    _create_sample_sqlite_db(src_db)
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir(parents=True)

    old_1 = backup_dir / "mlflow-2026-10-30T020001Z.sqlite.gz"
    old_2 = backup_dir / "mlflow-2026-11-01T020001Z.sqlite.gz"
    old_3 = backup_dir / "mlflow-2026-11-02T020001Z.sqlite.gz"
    for p in (old_1, old_2, old_3):
        p.write_bytes(b"old-mlflow-gz")

    fake_s3 = FakeS3()
    for p in (old_1, old_2, old_3):
        fake_s3.objects[f"mlflow/{p.name}"] = p.stat().st_size

    def fake_pg_dump(url, out_path):
        out_path.write_bytes(b"pg-dump-bytes")

    with (
        patch.object(bp, "run_pg_dump", side_effect=fake_pg_dump),
        patch.object(bp, "make_s3_client", return_value=fake_s3),
    ):
        rc = bp.main(
            [
                "--database-url",
                "postgresql://user:pass@localhost:5432/betting_system",
                "--local-dir",
                str(backup_dir),
                "--local-keep",
                "2",
                "--s3-bucket",
                "auspex-backups",
                "--mlflow-db",
                str(src_db),
            ],
            now=NOW,
        )

    assert rc == 0
    remaining_mlflow = sorted(p.name for p in backup_dir.glob("mlflow-*.sqlite.gz"))
    assert remaining_mlflow == [old_3.name, f"mlflow-{STAMP}.sqlite.gz"]
    assert f"mlflow/{old_1.name}" in fake_s3.heads
    assert f"mlflow/{old_2.name}" in fake_s3.heads
