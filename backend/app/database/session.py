"""Database sessions."""

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

Sessions = sessionmaker[Session]


def connect(url: str) -> tuple[Engine, Sessions]:
    """Return an engine and a session factory. Nothing connects until first use."""
    engine = create_engine(
        url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5, "options": "-c timezone=utc"},
    )
    return engine, sessionmaker(engine, expire_on_commit=False)
