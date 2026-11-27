import os
from collections.abc import Callable, Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.models.user import User

# Even an accidental call to the app's default engine must never reach local data.
os.environ["DATABASE_URL"] = "postgresql+psycopg://test:test@127.0.0.1:1/unused"


@pytest.fixture
def db_engine() -> Iterator[Engine]:
    engine = create_engine(
        "sqlite+pysqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, _connection_record) -> None:
        connection.execute("PRAGMA foreign_keys = ON")

    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def db(db_engine: Engine) -> Iterator[Session]:
    with Session(db_engine) as session:
        yield session


@pytest.fixture
def client(db_engine: Engine, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    from app.db.session import get_db
    from app.main import app

    monkeypatch.setenv(
        "JWT_SECRET", "test-only-key-long-enough-to-exercise-hs256-and-hs384"
    )
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    Base.metadata.create_all(db_engine)

    def override_get_db() -> Iterator[Session]:
        with Session(db_engine) as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        del app.dependency_overrides[get_db]


@pytest.fixture
def login(client: TestClient) -> Callable[[str], dict[str, str]]:
    def create_account_and_login(username: str) -> dict[str, str]:
        credentials = {"username": username, "password": "a-strong-test-password"}
        assert client.post("/auth/register", json=credentials).status_code == 201
        response = client.post("/auth/token", data=credentials)
        assert response.status_code == 200
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    return create_account_and_login


@pytest.fixture
def user_headers(login: Callable[[str], dict[str, str]]) -> dict[str, str]:
    return login("employee")


@pytest.fixture
def admin_headers(
    login: Callable[[str], dict[str, str]], db: Session
) -> dict[str, str]:
    headers = login("document-admin")
    admin = db.scalar(select(User).where(User.username == "document-admin"))
    assert admin is not None
    admin.role = "admin"
    db.commit()
    return headers
