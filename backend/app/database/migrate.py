"""Applies the Alembic migrations.

Run with ``python -m backend.app.database.migrate``.
"""

from pathlib import Path

from alembic import command
from alembic.config import Config

_MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations"


def alembic_config(url: str) -> Config:
    """Return an Alembic configuration for a database."""
    config = Config()
    config.set_main_option("script_location", str(_MIGRATIONS))
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return config


def upgrade(url: str) -> None:
    """Bring the database to the newest version."""
    command.upgrade(alembic_config(url), "head")


if __name__ == "__main__":
    from backend.app.core.config import Settings

    upgrade(Settings().database_url)  # type: ignore[call-arg]
