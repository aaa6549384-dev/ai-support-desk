from datetime import UTC, datetime, timedelta

import jwt
from pwdlib import PasswordHash

from app.core.config import get_jwt_secret

JWT_ALGORITHM = "HS256"
TOKEN_TTL = timedelta(minutes=30)
MAX_USER_ID = 2_147_483_647
password_hasher = PasswordHash.recommended()
DUMMY_PASSWORD_HASH = password_hasher.hash("dummy-password")


def create_access_token(user_id: int) -> str:
    now = datetime.now(UTC)
    return jwt.encode(
        {"sub": str(user_id), "iat": now, "exp": now + TOKEN_TTL},
        get_jwt_secret(),
        algorithm=JWT_ALGORITHM,
    )


def decode_access_token(token: str) -> int:
    claims = jwt.decode(
        token,
        get_jwt_secret(),
        algorithms=[JWT_ALGORITHM],
        options={"require": ["sub", "exp"]},
    )
    subject = claims["sub"]
    if not (isinstance(subject, str) and subject.isascii() and subject.isdecimal()):
        raise jwt.InvalidTokenError("Invalid user ID")
    if len(subject) > len(str(MAX_USER_ID)) or not 0 < int(subject) <= MAX_USER_ID:
        raise jwt.InvalidTokenError("Invalid user ID")
    return int(subject)
