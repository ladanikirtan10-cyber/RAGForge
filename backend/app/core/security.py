"""Password hashing and access tokens."""

import uuid
from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from backend.app.core.config import Settings
from backend.app.core.errors import AppError

_hasher = PasswordHasher()  # Argon2id with the library's recommended parameters
_DUMMY_HASH = _hasher.hash("no account has this password")
_ISSUER = "ragforge"


def hash_password(password: str) -> str:
    """Return a salted Argon2id hash."""
    return _hasher.hash(password)


def verify_password(password: str, stored: str | None) -> bool:
    """Check a password. Takes as long for a missing account (None) as for an existing one."""
    try:
        return _hasher.verify(stored or _DUMMY_HASH, password) and stored is not None
    except (VerificationError, InvalidHashError):
        return False


def create_token(user_id: uuid.UUID, settings: Settings) -> str:
    """Return a signed token that names the user and expires."""
    now = datetime.now(UTC)
    claims = {
        "sub": str(user_id),
        "iss": _ISSUER,
        "iat": now,
        "exp": now + timedelta(minutes=settings.token_minutes),
    }
    return jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm="HS256")


def read_token(token: str, settings: Settings) -> uuid.UUID:
    """Return the user ID in a valid token.

    Raises:
        AppError: If the token is forged, expired or malformed.
    """
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=["HS256"],  # fixed, so a token cannot choose "none"
            issuer=_ISSUER,
            options={"require": ["exp", "sub", "iss"]},
        )
        return uuid.UUID(claims["sub"])
    except (jwt.InvalidTokenError, ValueError) as error:
        raise not_authenticated() from error


def not_authenticated() -> AppError:
    """Return the error for a missing or invalid login."""
    return AppError(
        401, "not_authenticated", "Please log in.", headers={"WWW-Authenticate": "Bearer"}
    )
