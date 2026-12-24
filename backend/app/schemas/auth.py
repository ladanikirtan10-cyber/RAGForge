"""Accounts and logins."""

import uuid
from datetime import datetime
from typing import Annotated

from pydantic import AfterValidator, EmailStr, Field

from backend.app.schemas.common import Request, Response

Email = Annotated[EmailStr, AfterValidator(str.lower)]


class RegisterRequest(Request):
    """A new account."""

    email: Email
    password: str = Field(min_length=10, max_length=128)


class LoginRequest(Request):
    """A login."""

    email: Email
    password: str = Field(max_length=128)


class TokenResponse(Response):
    """An access token for the ``Authorization: Bearer`` header."""

    access_token: str
    token_type: str = "bearer"  # noqa: S105 - not a password
    expires_in: int
    """Seconds until the token expires."""


class UserResponse(Response):
    """An account."""

    id: uuid.UUID
    email: str
    created_at: datetime
