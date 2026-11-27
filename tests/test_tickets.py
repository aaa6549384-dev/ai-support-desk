from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.ticket import Ticket
from app.models.user import User

TICKET_DATA = {"title": "VPN problem", "description": "Connection failed"}


def test_ticket_crud(client: TestClient, user_headers: dict[str, str]) -> None:
    owner = client.get("/auth/me", headers=user_headers).json()
    created = client.post("/tickets/", json=TICKET_DATA, headers=user_headers)
    assert created.status_code == 201
    ticket = created.json()
    assert ticket == {
        **TICKET_DATA,
        "id": ticket["id"],
        "status": "open",
        "category": None,
        "priority": None,
        "owner_id": owner["id"],
    }

    url = f"/tickets/{ticket['id']}"
    assert client.get(url, headers=user_headers).json() == ticket
    assert client.get("/tickets/", headers=user_headers).json() == [ticket]

    changes = {"title": "VPN timeout", "status": "in_progress"}
    updated = client.patch(url, json=changes, headers=user_headers)
    assert updated.status_code == 200
    assert updated.json() == {**ticket, **changes}
    assert client.get(url, headers=user_headers).json() == updated.json()

    deleted = client.delete(url, headers=user_headers)
    assert deleted.status_code == 204
    assert deleted.content == b""
    assert client.get(url, headers=user_headers).status_code == 404
    assert client.get("/tickets/", headers=user_headers).json() == []


def test_other_users_tickets_are_hidden(
    client: TestClient,
    user_headers: dict[str, str],
    login: Callable[[str], dict[str, str]],
) -> None:
    ticket_id = client.post("/tickets/", json=TICKET_DATA, headers=user_headers).json()[
        "id"
    ]
    another_user = login("another-user")
    url = f"/tickets/{ticket_id}"
    assert client.get("/tickets/", headers=another_user).json() == []
    assert client.get(url, headers=another_user).status_code == 404
    assert (
        client.patch(url, json={"status": "closed"}, headers=another_user).status_code
        == 404
    )
    assert client.delete(url, headers=another_user).status_code == 404
    assert client.get(url, headers=user_headers).json()["status"] == "open"


def test_admin_can_manage_all_tickets(
    client: TestClient,
    db: Session,
    user_headers: dict[str, str],
    login: Callable[[str], dict[str, str]],
) -> None:
    ticket_id = client.post("/tickets/", json=TICKET_DATA, headers=user_headers).json()[
        "id"
    ]
    legacy_ticket = Ticket(
        title="Legacy issue", description="Created before owners were added"
    )
    db.add(legacy_ticket)
    db.commit()
    legacy_id = legacy_ticket.id
    db.rollback()
    assert client.get(f"/tickets/{legacy_id}", headers=user_headers).status_code == 404
    assert [
        ticket["id"] for ticket in client.get("/tickets/", headers=user_headers).json()
    ] == [ticket_id]

    operator_headers = login("operator")
    assert (
        client.get(f"/tickets/{ticket_id}", headers=operator_headers).status_code == 404
    )
    operator = db.scalar(select(User).where(User.username == "operator"))
    assert operator is not None
    operator.role = "admin"
    db.commit()

    # The token was issued while the operator still had the regular user role.
    response = client.get("/tickets/", headers=operator_headers)
    assert response.status_code == 200
    assert [ticket["id"] for ticket in response.json()] == [ticket_id, legacy_id]
    assert response.json()[1]["owner_id"] is None
    assert response.json()[1]["category"] is None
    assert response.json()[1]["priority"] is None
    for current_id in (ticket_id, legacy_id):
        url = f"/tickets/{current_id}"
        assert client.get(url, headers=operator_headers).status_code == 200
        assert (
            client.patch(
                url, json={"status": "closed"}, headers=operator_headers
            ).status_code
            == 200
        )
        assert client.delete(url, headers=operator_headers).status_code == 204


@pytest.mark.parametrize(
    "changes",
    [
        {"title": "a"},
        {"description": ""},
        {"owner_id": 99},
        {"category": "unknown"},
        {"priority": "urgent"},
    ],
)
def test_invalid_ticket_create(
    client: TestClient, user_headers: dict[str, str], changes: dict[str, object]
) -> None:
    response = client.post(
        "/tickets/", json={**TICKET_DATA, **changes}, headers=user_headers
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    "changes",
    [
        {"description": None},
        {"title": "a"},
        {"status": "unknown"},
        {"owner_id": 99},
        {"category": "unknown"},
        {"priority": "urgent"},
    ],
)
def test_invalid_ticket_update(
    client: TestClient, user_headers: dict[str, str], changes: dict[str, object]
) -> None:
    ticket = client.post("/tickets/", json=TICKET_DATA, headers=user_headers).json()
    url = f"/tickets/{ticket['id']}"
    assert client.patch(url, json=changes, headers=user_headers).status_code == 422
    assert client.get(url, headers=user_headers).json() == ticket


def test_unknown_ticket(client: TestClient, user_headers: dict[str, str]) -> None:
    assert client.get("/tickets/999", headers=user_headers).status_code == 404


def test_ticket_filters_preserve_visibility(
    client: TestClient,
    user_headers: dict[str, str],
    admin_headers: dict[str, str],
    login: Callable[[str], dict[str, str]],
) -> None:
    another_user = login("other-employee")
    classified = {**TICKET_DATA, "category": "network", "priority": "high"}
    own = client.post("/tickets/", json=classified, headers=user_headers).json()
    other = client.post("/tickets/", json=classified, headers=another_user).json()
    client.post("/tickets/", json=TICKET_DATA, headers=user_headers)

    params = {"status": "open", "category": "network", "priority": "high"}
    assert client.get("/tickets/", params=params, headers=user_headers).json() == [own]
    assert client.get("/tickets/", params=params, headers=admin_headers).json() == [
        own,
        other,
    ]
    assert (
        client.get(
            "/tickets/", params={"priority": "urgent"}, headers=user_headers
        ).status_code
        == 422
    )
