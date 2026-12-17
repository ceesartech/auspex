"""Unit tests for optional MLflow SQLite backup in scripts/backup_postgres.py."""

from __future__ import annotations

import gzip
import importlib.util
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
    spec = importlib.util.spec_from_file_location("backup_postgres_mlflow_test", REPO / "scripts" / "backup_postgres.py")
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


def test_backup_mlflow_sqlite_creates_valid_gzip_snapshot(tmp_path):
    src_db = tmp_path / "mlflow.db"
    _create_sample_sqlite_db(src_db)
    out_gz = tmp_path / "backups" / f"mlflow-{STAMP}.sqlite.gz"
    out_gz.parent.mkdir(parents=True)

    # Hold an open writer connection with an uncommitted insert to verify online-safe backup
    live_conn = sqlite3.connect(str(src_db))
    live_conn.execute("INSERT INTO experiments (experiment_id, name) VALUES (3, 'uncommitted')")

    try:
        bp.backup_mlflow_sqlite(src_db, out_gz)
    finally:
        live_conn.rollback()
        live_conn.close()

    assert out_gz.exists()
    restored_db = tmp_path / "restored.sqlite"
    with gzip.open(out_gz, "rb") as gz_in, restored_db.open("wb") as out_f:
        shutil.copyfileobj(gz_in, out_f)

    check_conn = sqlite3.connect(str(restored_db))
    rows = check_conn.execute("SELECT experiment_id, name FROM experiments ORDER BY experiment_id").fetchall()
    check_conn.close()
    assert rows == [(1, "soccer_goals"), (2, "nhl_moneyline")]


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
        f"postgres/mlflow-{STAMP}.sqlite.gz",
    ]
    assert fake_s3.heads == [
        f"postgres/betting_system-{STAMP}.dump",
        f"postgres/mlflow-{STAMP}.sqlite.gz",
    ]


def test_main_exits_1_when_mlflow_db_missing(tmp_path):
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
                "--mlflow-db",
                str(tmp_path / "missing.db"),
            ],
            now=NOW,
        )

    assert rc == 1
    assert not (backup_dir / f"mlflow-{STAMP}.sqlite.gz").exists()


def test_main_exits_2_when_mlflow_s3_upload_fails(tmp_path):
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

    assert rc == 2
    assert (backup_dir / f"mlflow-{STAMP}.sqlite.gz").exists()
