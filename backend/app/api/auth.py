"""Registration and login."""

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from backend.app.api.deps import ServicesDep, SessionDep, UserDep, limit_logins
from backend.app.core.config import Settings
from backend.app.core.errors import AppError
from backend.app.core.security import create_token, hash_password, verify_password
from backend.app.models import User
from backend.app.schemas.auth import LoginRequest, RegisterRequest, TokenResponse, UserResponse

router = APIRouter(prefix="/api/auth", tags=["Accounts"])


@router.post("/register", status_code=201, dependencies=[Depends(limit_logins)])
def register(body: RegisterRequest, services: ServicesDep, session: SessionDep) -> TokenResponse:
    """Create an account and log in."""
    if not services.settings.allow_registration:
        raise AppError(403, "registration_closed", "Registration is closed on this server.")
    user = User(email=body.email, password_hash=hash_password(body.password))
    session.add(user)
    try:
        session.commit()
    except IntegrityError as error:
        raise AppError(409, "email_taken", "This address already has an account.") from error
    return _token(user, services.settings)


@router.post("/login", dependencies=[Depends(limit_logins)])
def login(body: LoginRequest, services: ServicesDep, session: SessionDep) -> TokenResponse:
    """Exchange an address and password for a token."""
    user = session.scalar(select(User).where(User.email == body.email))
    if not verify_password(body.password, user.password_hash if user else None) or user is None:
        raise AppError(401, "invalid_credentials", "The address or password is wrong.")
    return _token(user, services.settings)


@router.get("/me")
def me(user: UserDep) -> UserResponse:
    """Return the logged-in account."""
    return UserResponse.model_validate(user)


def _token(user: User, settings: Settings) -> TokenResponse:
    return TokenResponse(
        access_token=create_token(user.id, settings), expires_in=settings.token_minutes * 60
    )
