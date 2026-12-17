"""Unit tests for /health, /ready, and / root endpoints."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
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


def _mock_pg_conn():
    mock_cursor = MagicMock()
    mock_cursor_ctx = MagicMock()
    mock_cursor_ctx.__enter__.return_value = mock_cursor
    mock_cursor_ctx.__exit__.return_value = False
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cursor_ctx
    return mock_conn, mock_cursor


def test_ready_returns_200_when_postgres_and_redis_ok():
    main = _main()
    mock_conn, mock_cursor = _mock_pg_conn()

    mock_redis = MagicMock()
    mock_redis.ping.return_value = True

    with (
        patch.object(main.psycopg2, "connect", return_value=mock_conn) as mock_pg_connect,
        patch.object(main.Redis, "from_url", return_value=mock_redis) as mock_redis_from_url,
    ):
        resp = _client().get("/ready")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["checks"] == {"postgres": "ok", "redis": "ok"}
    assert isinstance(body["timestamp"], float)
    mock_pg_connect.assert_called_once_with(
        main.settings.DATABASE_URL,
        connect_timeout=main.READINESS_TIMEOUT_SECONDS,
        options=f"-c statement_timeout={main.READINESS_STATEMENT_TIMEOUT_MS}",
    )
    mock_cursor.execute.assert_called_once_with("SELECT 1")
    mock_conn.close.assert_called_once()
    mock_redis_from_url.assert_called_once_with(
        main.settings.REDIS_URL,
        socket_connect_timeout=main.READINESS_TIMEOUT_SECONDS,
        socket_timeout=main.READINESS_TIMEOUT_SECONDS,
    )
    mock_redis.ping.assert_called_once()
    mock_redis.close.assert_called_once()


def test_ready_closes_connections_when_probe_queries_fail():
    main = _main()
    mock_conn, mock_cursor = _mock_pg_conn()
    mock_cursor.execute.side_effect = RuntimeError("statement timeout")

    mock_redis = MagicMock()
    mock_redis.ping.side_effect = TimeoutError("redis read timeout")

    with (
        patch.object(main.psycopg2, "connect", return_value=mock_conn),
        patch.object(main.Redis, "from_url", return_value=mock_redis),
    ):
        resp = _client().get("/ready")

    assert resp.status_code == 503
    assert resp.json()["checks"] == {"postgres": "unavailable", "redis": "unavailable"}
    mock_conn.close.assert_called_once()
    mock_redis.close.assert_called_once()


def test_ready_returns_503_when_postgres_down_without_secret_leak():
    main = _main()
    mock_redis = MagicMock()
    mock_redis.ping.return_value = True

    with (
        patch.object(
            main.psycopg2,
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
    mock_conn, _ = _mock_pg_conn()

    with (
        patch.object(main.psycopg2, "connect", return_value=mock_conn),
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


async def test_ready_bounds_concurrency():
    main = _main()
    lock = threading.Lock()
    active = 0
    max_active = 0

    def slow_pg():
        nonlocal active, max_active
        with lock:
            active += 1
            if active > max_active:
                max_active = active
        try:
            time.sleep(0.03)
            return True
        finally:
            with lock:
                active -= 1

    with (
        patch.object(main, "_check_postgres", side_effect=slow_pg),
        patch.object(main, "_check_redis", return_value=True),
    ):
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            responses = await asyncio.gather(*[client.get("/ready") for _ in range(12)])

    assert all(r.status_code == 200 for r in responses)
    assert 1 <= max_active <= main.READINESS_MAX_CONCURRENCY


async def test_ready_returns_503_when_concurrency_cap_saturated(monkeypatch):
    main = _main()
    monkeypatch.setattr(main, "READINESS_TIMEOUT_SECONDS", 0.05)
    sem = asyncio.Semaphore(1)
    await sem.acquire()
    monkeypatch.setattr(main, "_readiness_semaphore", sem)

    with (
        patch.object(main, "_check_postgres", side_effect=AssertionError("should not probe when saturated")),
        patch.object(main, "_check_redis", side_effect=AssertionError("should not probe when saturated")),
    ):
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/ready")

    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "not_ready"
    assert body["checks"] == {"postgres": "unavailable", "redis": "unavailable"}
