"""FastAPI application entry point"""

import asyncio
import logging
import time
from contextlib import asynccontextmanager

import psycopg2
from config import DEV_JWT_SECRET, jwt_secret_issue, settings
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from middleware.error_handler import error_handler_middleware
from middleware.metrics import metrics_middleware
from middleware.rate_limiter import RateLimitMiddleware
from prometheus_client import make_asgi_app
from redis import Redis
from routes import accuracy, decisions, lottery, matches
from routes import models as model_routes
from routes import odds, predictions, races, recommendations, user, websocket

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    # Startup
    logger.info("Starting Auspex API...")
    logger.info("Environment: %s (api %s)", settings.ENVIRONMENT, settings.API_VERSION)

    # A production API signing JWTs with the committed dev default lets anyone
    # with repo access mint valid tokens. By default this is a CRITICAL log,
    # not a refusal: an unverified deploy must not be taken down by the guard.
    # Once REQUIRE_STRONG_JWT_SECRET is true (after the operator confirms the
    # deploy .env has a real secret), the same condition refuses startup.
    issue = jwt_secret_issue(settings.JWT_SECRET, settings.ENVIRONMENT)
    if issue:
        insecure_default = settings.ENVIRONMENT == "production" and settings.JWT_SECRET == DEV_JWT_SECRET
        if insecure_default and settings.REQUIRE_STRONG_JWT_SECRET:
            raise RuntimeError(issue + " (REQUIRE_STRONG_JWT_SECRET=true)")
        if insecure_default:
            logger.critical(issue)
        else:
            logger.warning(issue)

    # Load ML models into the process-wide registry. Subsequent requests
    # reuse the loaded artifacts instead of re-reading joblib pickles.
    from services.prediction_service import load_models_into_process

    load_models_into_process()

    logger.info("API ready to serve requests")

    yield

    # Shutdown
    logger.info("Shutting down API...")


# Create FastAPI app
app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    description="Auspex — sports prediction & recommendation analytics API",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rate limiting middleware
app.add_middleware(RateLimitMiddleware)

# Custom middleware
app.middleware("http")(error_handler_middleware)
app.middleware("http")(metrics_middleware)

# Include routers
app.include_router(predictions.router, prefix="/api/v1/predictions", tags=["Predictions"])
app.include_router(recommendations.router, prefix="/api/v1/recommendations", tags=["Recommendations"])
app.include_router(matches.router, prefix="/api/v1/matches", tags=["Matches"])
app.include_router(races.router, prefix="/api/v1/races", tags=["Horse Racing"])
app.include_router(odds.router, prefix="/api/v1/odds", tags=["Odds"])
app.include_router(user.router, prefix="/api/v1/user", tags=["User"])
app.include_router(model_routes.router, prefix="/api/v1/models", tags=["Models"])
app.include_router(lottery.router, prefix="/api/v1/lottery", tags=["Lottery"])
app.include_router(accuracy.router, prefix="/api/v1/accuracy", tags=["Accuracy"])
app.include_router(decisions.router, prefix="/api/v1/decisions", tags=["Decisions"])

if settings.ENABLE_WEBSOCKET:
    app.include_router(websocket.router, prefix="/ws", tags=["WebSocket"])

# Prometheus metrics endpoint
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)


# Exception handlers
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle validation errors"""
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "Validation Error",
            "detail": exc.errors(),
            "timestamp": time.time(),
        },
    )


READINESS_TIMEOUT_SECONDS = 2
READINESS_STATEMENT_TIMEOUT_MS = 2000
READINESS_MAX_CONCURRENCY = 4
_readiness_semaphore = asyncio.Semaphore(READINESS_MAX_CONCURRENCY)


def _check_postgres() -> bool:
    """Verify PostgreSQL connectivity with SELECT 1 on a dedicated short-lived connection."""
    conn = psycopg2.connect(
        settings.DATABASE_URL,
        connect_timeout=READINESS_TIMEOUT_SECONDS,
        options=f"-c statement_timeout={READINESS_STATEMENT_TIMEOUT_MS}",
    )
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
        return True
    finally:
        conn.close()


def _check_redis() -> bool:
    """Verify Redis connectivity with PING."""
    client = Redis.from_url(
        settings.REDIS_URL,
        socket_connect_timeout=READINESS_TIMEOUT_SECONDS,
        socket_timeout=READINESS_TIMEOUT_SECONDS,
    )
    try:
        return bool(client.ping())
    finally:
        client.close()


async def _run_check(name: str, fn) -> str:
    """Run a blocking dependency check within READINESS_TIMEOUT_SECONDS."""
    try:
        ok = await asyncio.wait_for(asyncio.to_thread(fn), timeout=READINESS_TIMEOUT_SECONDS)
        return "ok" if ok else "unavailable"
    except Exception as exc:
        logger.warning("Readiness check failed for %s: %s", name, type(exc).__name__)
        return "unavailable"


# Health check (liveness - fast, dependency-free)
@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "version": settings.API_VERSION,
        "timestamp": time.time(),
    }


# Readiness check (verifies PostgreSQL and Redis)
@app.get("/ready", status_code=status.HTTP_200_OK)
async def readiness_check():
    """Readiness check endpoint verifying Postgres and Redis connectivity"""
    acquired = False
    try:
        await asyncio.wait_for(_readiness_semaphore.acquire(), timeout=READINESS_TIMEOUT_SECONDS)
        acquired = True
        pg_status, redis_status = await asyncio.gather(
            _run_check("postgres", _check_postgres),
            _run_check("redis", _check_redis),
        )
    except asyncio.TimeoutError:
        logger.warning("Readiness check concurrency cap reached")
        pg_status, redis_status = "unavailable", "unavailable"
    finally:
        if acquired:
            _readiness_semaphore.release()

    checks = {"postgres": pg_status, "redis": redis_status}
    all_ok = pg_status == "ok" and redis_status == "ok"
    payload = {
        "status": "ready" if all_ok else "not_ready",
        "checks": checks,
        "timestamp": time.time(),
    }
    return JSONResponse(
        status_code=status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload,
    )


# Root endpoint
@app.get("/", status_code=status.HTTP_200_OK)
async def root():
    """Root endpoint"""
    return {
        "message": "Auspex API",
        "version": settings.API_VERSION,
        "docs": "/docs",
        "health": "/health",
        "ready": "/ready",
    }
