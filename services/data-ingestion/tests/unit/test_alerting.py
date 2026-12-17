"""Unit tests for Airflow Telegram failure alerting (dags/alerting.py)."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

REPO_SVC = Path(__file__).resolve().parents[2]


def _load_alerting():
    spec = importlib.util.spec_from_file_location("airflow_alerting_under_test", REPO_SVC / "dags" / "alerting.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


alerting = _load_alerting()


def _sample_context():
    dag = MagicMock()
    dag.dag_id = "auspex_pipeline"
    ti = MagicMock()
    ti.task_id = "fetch_upcoming"
    ti.try_number = 1
    ti.log_url = "http://localhost:8080/log"
    return {
        "dag": dag,
        "task_instance": ti,
        "run_id": "manual__2026-11-03",
        "exception": RuntimeError("boom"),
    }


def test_notify_failure_warns_when_disabled(monkeypatch, caplog):
    monkeypatch.setenv("ENABLE_TELEGRAM_NOTIFICATIONS", "false")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)

    with (
        caplog.at_level(logging.WARNING),
        patch.object(alerting.requests, "post") as mock_post,
    ):
        alerting.notify_failure(_sample_context())

    mock_post.assert_not_called()
    assert any(r.levelno == logging.WARNING and "ENABLE_TELEGRAM_NOTIFICATIONS" in r.message for r in caplog.records)


def test_notify_failure_errors_when_enabled_but_missing_credentials_without_secret_leak(monkeypatch, caplog):
    secret_token = "123456:supersecret_bot_token"
    monkeypatch.setenv("ENABLE_TELEGRAM_NOTIFICATIONS", "true")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", secret_token)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)

    with (
        caplog.at_level(logging.WARNING),
        patch.object(alerting.requests, "post") as mock_post,
    ):
        alerting.notify_failure(_sample_context())

    mock_post.assert_not_called()
    error_msgs = [r.message for r in caplog.records if r.levelno == logging.ERROR]
    assert error_msgs
    assert "TELEGRAM_CHAT_ID" in error_msgs[0]
    assert secret_token not in caplog.text


def test_notify_failure_posts_when_configured(monkeypatch, caplog):
    monkeypatch.setenv("ENABLE_TELEGRAM_NOTIFICATIONS", "true")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:tok")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999")

    mock_resp = MagicMock()
    with (
        caplog.at_level(logging.INFO),
        patch.object(alerting.requests, "post", return_value=mock_resp) as mock_post,
    ):
        alerting.notify_failure(_sample_context())

    mock_post.assert_called_once()
    mock_resp.raise_for_status.assert_called_once()
    assert mock_post.call_args.kwargs["json"]["chat_id"] == "999"


def test_notify_failure_http_error_never_logs_bot_token(monkeypatch, caplog):
    secret_token = "FAKE_BOT_TOKEN_12345"
    monkeypatch.setenv("ENABLE_TELEGRAM_NOTIFICATIONS", "true")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", secret_token)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999")

    mock_resp = MagicMock()
    mock_resp.status_code = 403
    mock_resp.raise_for_status.side_effect = requests.HTTPError(
        f"403 Client Error: Forbidden for url: https://api.telegram.org/bot{secret_token}/sendMessage",
        response=mock_resp,
    )

    with (
        caplog.at_level(logging.WARNING),
        patch.object(alerting.requests, "post", return_value=mock_resp),
    ):
        alerting.notify_failure(_sample_context())

    assert secret_token not in caplog.text
    for rec in caplog.records:
        assert secret_token not in rec.getMessage()
    assert any("HTTPError" in r.getMessage() and "403" in r.getMessage() for r in caplog.records)


def test_notify_failure_request_exception_never_logs_bot_token(monkeypatch, caplog):
    secret_token = "FAKE_BOT_TOKEN_12345"
    monkeypatch.setenv("ENABLE_TELEGRAM_NOTIFICATIONS", "true")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", secret_token)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999")

    err = requests.ConnectionError(
        f"HTTPSConnectionPool(host='api.telegram.org', port=443): Max retries exceeded with url: "
        f"/bot{secret_token}/sendMessage"
    )

    with (
        caplog.at_level(logging.WARNING),
        patch.object(alerting.requests, "post", side_effect=err),
    ):
        alerting.notify_failure(_sample_context())

    assert secret_token not in caplog.text
    for rec in caplog.records:
        assert secret_token not in rec.getMessage()
    assert any("ConnectionError" in r.getMessage() for r in caplog.records)
