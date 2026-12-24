import pytest

from backend.app.core.config import Settings

SECRET = "x" * 32


@pytest.mark.parametrize("scheme", ["postgres", "postgresql", "postgresql+psycopg"])
def test_database_addresses_of_hosting_providers_are_understood(scheme):
    settings = Settings(
        _env_file=None, database_url=f"{scheme}://u:p@h/d?sslmode=require", jwt_secret=SECRET
    )
    assert settings.database_url == "postgresql+psycopg://u:p@h/d?sslmode=require"
