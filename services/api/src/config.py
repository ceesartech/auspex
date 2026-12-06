"""API configuration"""

import os
from typing import List

from pydantic_settings import BaseSettings

# The secret committed since the first dev checkout. Never valid in
# production: anyone with repo access can mint admin tokens with it.
DEV_JWT_SECRET = "dev-secret-change-in-production"


def jwt_secret_issue(secret: str, environment: str) -> str | None:
    """Return a human-readable security problem with the JWT secret, or None.

    Pure and side-effect free so the startup guard is unit-testable. The
    caller decides whether a production default is a warning or a refusal.
    """
    if environment == "production" and secret == DEV_JWT_SECRET:
        return (
            "JWT_SECRET is the committed development default in a production environment. "
            "Set JWT_SECRET in the deploy .env and restart the api; every issued token is forgeable."
        )
    if len(secret) < 32:
        return "JWT_SECRET is shorter than 32 characters; use a generated 32+ character secret."
    return None


class Settings(BaseSettings):
    """Application settings"""

    # API
    API_TITLE: str = "Auspex API"
    API_VERSION: str = "1.0.0"
    # "production" in compose; "development" for a local checkout. Used only
    # for fail-loud configuration checks (see main.lifespan).
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # Database
    DATABASE_URL: str = os.getenv("DATABASE_URL", "postgresql://betting:betting@localhost:5432/betting_system")

    # Redis
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    REDIS_CACHE_TTL: int = 3600  # 1 hour

    # JWT
    JWT_SECRET: str = os.getenv("JWT_SECRET", DEV_JWT_SECRET)
    JWT_ALGORITHM: str = "HS256"
    # Flip to true after confirming the deploy .env has a real JWT_SECRET:
    # then a production api with the dev default refuses to start instead of
    # only logging CRITICAL. Default false so an unverified deploy cannot be
    # taken down by this guard.
    REQUIRE_STRONG_JWT_SECRET: bool = False
    # Session lifetime. The frontend decodes the JWT `exp` claim and enforces
    # it client-side (auto-logout + "session expired" notice), so this is the
    # single knob for how long a login lasts. 168h = 7 days.
    JWT_EXPIRATION_HOURS: int = 168

    # User
    USER_DOB: str = os.getenv("USER_DOB", "1994-05-09")

    # CORS
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:8000",
        "https://yourdomain.com",
    ]

    # Rate Limiting
    RATE_LIMIT_REQUESTS: int = 100
    RATE_LIMIT_WINDOW: int = 60  # seconds

    # Celery
    CELERY_BROKER_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/1")
    CELERY_RESULT_BACKEND: str = os.getenv("REDIS_URL", "redis://localhost:6379/2")

    # Model paths
    MODEL_PATH: str = "/app/models"

    # Feature flags
    ENABLE_WEBSOCKET: bool = True
    ENABLE_PREDICTIONS: bool = True
    ENABLE_NOTIFICATIONS: bool = False

    class Config:
        env_file = ".env"
        case_sensitive = True
        extra = "ignore"


settings = Settings()
