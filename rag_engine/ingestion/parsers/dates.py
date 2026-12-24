"""Date handling shared by the parsers."""

from datetime import UTC, datetime


def as_utc(moment: datetime | None) -> datetime | None:
    """Return ``moment`` in UTC. Files often omit the time zone; UTC is then assumed."""
    if moment is None:
        return None
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)
