"""What the tables have in common."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, MetaData, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base of all tables. Constraint names are fixed, so migrations can refer to them."""

    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s",
            "pk": "pk_%(table_name)s",
        }
    )
    type_annotation_map = {  # noqa: RUF012 - read by SQLAlchemy, never changed
        dict[str, Any]: JSONB,
        list[Any]: JSONB,
        datetime: DateTime(timezone=True),
    }


class Identified:
    """A random primary key, which does not reveal how many rows there are."""

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)


class Timestamped:
    """When a row was created and last changed."""

    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())


def owned_by(column: str) -> Any:  # noqa: ANN401 - SQLAlchemy resolves the type
    """Return a foreign key whose row disappears together with the row it points at."""
    return mapped_column(ForeignKey(column, ondelete="CASCADE"), index=True)


def refers_to(column: str) -> Any:  # noqa: ANN401 - SQLAlchemy resolves the type
    """Return a foreign key that becomes empty when the row it points at is deleted."""
    return mapped_column(ForeignKey(column, ondelete="SET NULL"), index=True)
