"""Unit tests for /health, /ready, and / root endpoints."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))


def _main():
    import main

    return main


def _client() -> TestClient:
    return TestClient(_main().app)


def test_root_advertises_health_and_ready():
    resp = _client().get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["health"] == "/health"
    assert body["ready"] == "/ready"


def test_health_is_dependency_free():
    main = _main()
    with (
        patch.object(main, "_check_postgres", side_effect=AssertionError("should not check postgres")),
        patch.object(main, "_check_redis", side_effect=AssertionError("should not check redis")),
    ):
        resp = _client().get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert "timestamp" in body


def test_ready_returns_200_when_postgres_and_redis_ok():
    main = _main()
    mock_conn = MagicMock()
    mock_ctx = MagicMock()
    mock_ctx.__enter__.return_value = mock_conn
    mock_ctx.__exit__.return_value = False

    mock_redis = MagicMock()
    mock_redis.ping.return_value = True

    with (
        patch.object(main.engine, "connect", return_value=mock_ctx),
        patch.object(main.Redis, "from_url", return_value=mock_redis),
    ):
        resp = _client().get("/ready")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["checks"] == {"postgres": "ok", "redis": "ok"}
    assert isinstance(body["timestamp"], float)
    mock_conn.execute.assert_called_once()
    mock_redis.ping.assert_called_once()
    mock_redis.close.assert_called_once()


def test_ready_returns_503_when_postgres_down_without_secret_leak():
    main = _main()
    mock_redis = MagicMock()
    mock_redis.ping.return_value = True

    with (
        patch.object(
            main.engine,
            "connect",
            side_effect=RuntimeError("connection failed: postgresql://betting:supersecret_pg@db:5432/auspex"),
        ),
        patch.object(main.Redis, "from_url", return_value=mock_redis),
    ):
        resp = _client().get("/ready")

    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "not_ready"
    assert body["checks"] == {"postgres": "unavailable", "redis": "ok"}
    assert "supersecret_pg" not in resp.text
    assert "postgresql://" not in resp.text


def test_ready_returns_503_when_redis_down_without_secret_leak():
    main = _main()
    mock_conn = MagicMock()
    mock_ctx = MagicMock()
    mock_ctx.__enter__.return_value = mock_conn
    mock_ctx.__exit__.return_value = False

    with (
        patch.object(main.engine, "connect", return_value=mock_ctx),
        patch.object(
            main.Redis,
            "from_url",
            side_effect=ConnectionError("AUTH failed for redis://:supersecret_redis@redis:6379/0"),
        ),
    ):
        resp = _client().get("/ready")

    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "not_ready"
    assert body["checks"] == {"postgres": "ok", "redis": "unavailable"}
    assert "supersecret_redis" not in resp.text
    assert "redis://" not in resp.text


def test_ready_returns_503_on_timeout():
    main = _main()
    with (
        patch.object(main, "_check_postgres", side_effect=asyncio.TimeoutError),
        patch.object(main, "_check_redis", return_value=False),
    ):
        resp = _client().get("/ready")

    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "not_ready"
    assert body["checks"] == {"postgres": "unavailable", "redis": "unavailable"}
