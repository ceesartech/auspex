"""Database connection and session management"""

import logging
from contextlib import contextmanager

from config import settings
from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

logger = logging.getLogger(__name__)

# Connection-pool sizing. The api runs 4 uvicorn workers and each worker
# gets its own pool, so the old 10 + 20 ceiling could open 120 connections
# against Postgres' default max_connections=100 (Airflow, Celery and the
# batch scripts compete for the same budget). 5 + 10 keeps the worst case at
# 60 and leaves headroom.
#
# The server-side timeouts are the other half of the guard: a single hung
# analytical query used to hold a connection indefinitely, so a few slow
# requests could exhaust the pool and take the whole API down. 60 s is far
# above every serving query and well below "wedged"; idle transactions are
# reaped after 60 s so a leaked session cannot pin a snapshot forever.
_connect_args = {}
if settings.DATABASE_URL.startswith("postgresql"):
    _connect_args["options"] = (
        "-c statement_timeout=60000 " "-c idle_in_transaction_session_timeout=60000 " "-c application_name=auspex-api"
    )

engine = create_engine(
    settings.DATABASE_URL,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
    pool_timeout=30,
    pool_recycle=1800,
    connect_args=_connect_args,
    echo=False,
)

# Session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


@contextmanager
def get_db_context():
    """Database session context manager"""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_db():
    """Dependency for FastAPI routes"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
