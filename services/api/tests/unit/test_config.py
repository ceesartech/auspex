"""JWT secret startup guard: the dev default is reported in production, a
short secret is reported everywhere, and a real 32+ character secret is
accepted. The refusal switch is tested through the pure helper so the test
never loads models or starts the app."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from config import DEV_JWT_SECRET, jwt_secret_issue  # noqa: E402


def test_production_default_is_reported():
    issue = jwt_secret_issue(DEV_JWT_SECRET, "production")
    assert issue is not None
    assert "committed development default" in issue


def test_development_default_is_only_a_short_secret_issue():
    issue = jwt_secret_issue(DEV_JWT_SECRET, "development")
    assert issue is not None
    assert "shorter than 32" in issue


def test_short_secret_is_reported_in_production():
    assert jwt_secret_issue("too-short", "production") is not None


def test_real_secret_is_accepted():
    assert jwt_secret_issue("x" * 32, "production") is None
    assert jwt_secret_issue("a-real-generated-secret-32-chars!!", "production") is None
