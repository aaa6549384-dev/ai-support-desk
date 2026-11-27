import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session


def test_health_check(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readiness_check(client: TestClient) -> None:
    response = client.get("/health/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_readiness_sanitizes_database_failures(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise OperationalError(None, None, RuntimeError("private database details"))

    monkeypatch.setattr(Session, "execute", fail)
    response = client.get("/health/ready")
    assert response.status_code == 503
    assert response.json() == {"detail": "The database is unavailable"}
    assert client.get("/health").status_code == 200
