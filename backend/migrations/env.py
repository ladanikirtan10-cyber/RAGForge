"""Alembic entry point."""

import os

from alembic import context
from sqlalchemy import create_engine, text

from backend.app.models import Base

url = context.config.get_main_option("sqlalchemy.url") or os.environ["RAGFORGE_DATABASE_URL"]

if context.is_offline_mode():
    context.configure(url=url, target_metadata=Base.metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    engine = create_engine(url)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata, compare_type=True)
        with context.begin_transaction():
            # Servers that start together take turns. The number only has to be the same for all.
            connection.execute(text("SELECT pg_advisory_xact_lock(7264363)"))
            context.run_migrations()
    engine.dispose()
