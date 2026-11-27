from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.api.dependencies import CurrentUser, DbSession, unauthorized
from app.core.security import DUMMY_PASSWORD_HASH, create_access_token, password_hasher
from app.models.user import User
from app.schemas.user import MAX_PASSWORD_LENGTH, AccessToken, UserCreate, UserRead

router = APIRouter(prefix="/auth", tags=["Auth"])


@router.post("/register", response_model=UserRead, status_code=status.HTTP_201_CREATED)
def register(data: UserCreate, db: DbSession) -> User:
    user = User(
        username=data.username,
        password_hash=password_hasher.hash(data.password.get_secret_value()),
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        existing_id = db.scalar(select(User.id).where(User.username == data.username))
        if existing_id is None:
            raise
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="Username already registered"
        ) from None

    db.refresh(user)
    return user


@router.post("/token")
def issue_token(
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
    db: DbSession,
    response: Response,
) -> AccessToken:
    username = form.username.strip()
    if (
        not 3 <= len(username) <= 64
        or "\x00" in username
        or len(form.password) > MAX_PASSWORD_LENGTH
    ):
        raise unauthorized("Invalid username or password")

    user = db.scalar(select(User).where(User.username == username))
    stored_hash = user.password_hash if user else DUMMY_PASSWORD_HASH
    password_valid = password_hasher.verify(form.password, stored_hash)
    if user is None or not user.is_active or not password_valid:
        raise unauthorized("Invalid username or password")

    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return AccessToken(access_token=create_access_token(user.id))


@router.get("/me", response_model=UserRead)
def read_current_user(current_user: CurrentUser) -> User:
    return current_user
