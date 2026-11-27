from datetime import UTC, datetime, timedelta

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_jwt_secret
from app.models.user import User

CREDENTIALS = {"username": "employee", "password": "a-strong-test-password"}


def test_register_and_login(client: TestClient, db: Session) -> None:
    registered = client.post("/auth/register", json=CREDENTIALS)
    assert registered.status_code == 201
    expected = {
        "id": registered.json()["id"],
        "username": "employee",
        "role": "user",
        "is_active": True,
    }
    assert registered.json() == expected

    user = db.scalar(select(User).where(User.username == "employee"))
    assert user is not None
    assert user.password_hash.startswith("$argon2id$")
    assert CREDENTIALS["password"] not in user.password_hash

    token = client.post("/auth/token", data={**CREDENTIALS, "grant_type": "password"})
    assert token.status_code == 200
    assert token.headers["Cache-Control"] == "no-store"
    assert token.json()["token_type"] == "bearer"
    headers = {"Authorization": f"Bearer {token.json()['access_token']}"}
    current = client.get("/auth/me", headers=headers)
    assert current.status_code == 200
    assert current.json() == expected


def test_repeated_username(client: TestClient) -> None:
    assert client.post("/auth/register", json=CREDENTIALS).status_code == 201
    repeated = {**CREDENTIALS, "username": " employee "}
    assert client.post("/auth/register", json=repeated).status_code == 409


@pytest.mark.parametrize(
    "changes",
    [{"role": "admin"}, {"password": "zXq95"}, {"username": "x"}, {"is_active": False}],
)
def test_invalid_registration(client: TestClient, changes: dict[str, object]) -> None:
    credentials = {**CREDENTIALS, **changes}
    response = client.post("/auth/register", json=credentials)
    assert response.status_code == 422
    assert credentials["password"] not in response.text


def test_invalid_login_form_does_not_echo_password(client: TestClient) -> None:
    response = client.post("/auth/token", data={**CREDENTIALS, "grant_type": "other"})
    assert response.status_code == 422
    assert CREDENTIALS["password"] not in response.text


def test_wrong_password_or_unknown_user(
    client: TestClient, user_headers: dict[str, str]
) -> None:
    wrong_password = client.post(
        "/auth/token", data={**CREDENTIALS, "password": "incorrect"}
    )
    unknown_user = client.post(
        "/auth/token", data={**CREDENTIALS, "username": "unknown"}
    )
    assert wrong_password.status_code == unknown_user.status_code == 401
    assert wrong_password.json() == unknown_user.json()
    assert wrong_password.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.parametrize(
    "method, path",
    [
        ("GET", "/auth/me"),
        ("POST", "/tickets/"),
        ("GET", "/tickets/"),
        ("GET", "/tickets/1"),
        ("PATCH", "/tickets/1"),
        ("DELETE", "/tickets/1"),
    ],
)
def test_token_required(client: TestClient, method: str, path: str) -> None:
    response = client.request(method, path)
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_invalid_tokens(client: TestClient, user_headers: dict[str, str]) -> None:
    user_id = str(client.get("/auth/me", headers=user_headers).json()["id"])
    now = datetime.now(UTC)
    secret = get_jwt_secret()
    claims = {"sub": user_id, "exp": now + timedelta(minutes=5)}
    invalid_tokens = [
        "malformed-token",
        jwt.encode(claims, "another-secret-at-least-32-bytes-long", algorithm="HS256"),
        jwt.encode(claims, secret, algorithm="HS384"),
        jwt.encode({"sub": user_id}, secret, algorithm="HS256"),
        jwt.encode(
            {**claims, "exp": now - timedelta(seconds=1)}, secret, algorithm="HS256"
        ),
        jwt.encode({**claims, "sub": "invalid"}, secret, algorithm="HS256"),
        jwt.encode({**claims, "sub": "999"}, secret, algorithm="HS256"),
    ]
    for token in invalid_tokens:
        response = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 401


def test_inactive_user(
    client: TestClient, db: Session, user_headers: dict[str, str]
) -> None:
    user = db.scalar(select(User).where(User.username == "employee"))
    assert user is not None
    user.is_active = False
    db.commit()

    assert client.get("/auth/me", headers=user_headers).status_code == 401
    assert client.post("/auth/token", data=CREDENTIALS).status_code == 401


def test_swagger_oauth_configuration(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    schemes = schema["components"]["securitySchemes"]
    assert (
        schemes["OAuth2PasswordBearer"]["flows"]["password"]["tokenUrl"] == "auth/token"
    )
    assert schema["paths"]["/tickets/"]["post"]["security"] == [
        {"OAuth2PasswordBearer": []}
    ]
