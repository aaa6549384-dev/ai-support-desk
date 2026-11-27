import json

import pytest
from fastapi.testclient import TestClient

from app.ai.providers.base import LlmProviderError
from app.api.llm import get_llm_provider
from app.main import app

DESCRIPTION = "После обновления VPN не подключается, обходного пути нет."
SUGGESTION = {
    "title": "Сбой подключения к VPN",
    "category": "network",
    "priority": "high",
}


def test_classification_requires_authentication(client: TestClient) -> None:
    response = client.post("/tickets/classify", json={"description": DESCRIPTION})
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"description": " \n\t "},
        {"description": "a" * 4001},
        {"description": "before\x00after"},
        {"description": 123},
        {"description": DESCRIPTION, "owner_id": 99},
    ],
)
def test_classification_rejects_invalid_input(
    client: TestClient, user_headers: dict[str, str], body: dict[str, object]
) -> None:
    response = client.post("/tickets/classify", json=body, headers=user_headers)
    assert response.status_code == 422


def test_classification_returns_only_a_preview(
    client: TestClient, user_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    class Classifier:
        name = "test"

        async def generate(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            response_schema: dict[str, object],
        ) -> str:
            assert "untrusted data" in system_prompt
            assert json.loads(user_prompt) == {"description": DESCRIPTION}
            assert response_schema["required"] == ["title", "category", "priority"]
            assert response_schema["additionalProperties"] is False
            return json.dumps(SUGGESTION)

    monkeypatch.setitem(app.dependency_overrides, get_llm_provider, Classifier)
    preview = client.post(
        "/tickets/classify",
        json={"description": f"  {DESCRIPTION}\n "},
        headers=user_headers,
    )
    assert preview.status_code == 200
    assert preview.json() == SUGGESTION
    assert preview.headers["Cache-Control"] == "no-store"
    assert client.get("/tickets/", headers=user_headers).json() == []

    created = client.post(
        "/tickets/",
        json={**preview.json(), "description": DESCRIPTION, "priority": "medium"},
        headers=user_headers,
    )
    assert created.status_code == 201
    ticket = created.json()
    assert ticket["title"] == SUGGESTION["title"]
    assert ticket["category"] == "network"
    assert ticket["priority"] == "medium"

    url = f"/tickets/{ticket['id']}"
    edited = client.patch(
        url, json={"category": None, "status": "in_progress"}, headers=user_headers
    )
    assert edited.status_code == 200
    assert client.get(url, headers=user_headers).json() == {
        **ticket,
        "category": None,
        "status": "in_progress",
    }


def test_classification_works_with_the_fake_provider(
    client: TestClient, user_headers: dict[str, str]
) -> None:
    response = client.post(
        "/tickets/classify", json={"description": DESCRIPTION}, headers=user_headers
    )
    assert response.status_code == 200
    assert response.json() == {
        "title": "IT support request",
        "category": "other",
        "priority": "medium",
    }


@pytest.mark.parametrize(
    "completion",
    [
        "not JSON",
        json.dumps({**SUGGESTION, "title": " \n "}),
        json.dumps({**SUGGESTION, "title": "a" * 201}),
        json.dumps({**SUGGESTION, "category": "unknown"}),
        json.dumps({**SUGGESTION, "priority": "critical"}),
        json.dumps({**SUGGESTION, "owner_id": 999}),
        json.dumps({"title": SUGGESTION["title"], "category": "network"}),
    ],
)
def test_classification_rejects_invalid_provider_output(
    client: TestClient,
    user_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    completion: str,
) -> None:
    class InvalidProvider:
        name = "invalid"

        async def generate(self, **_kwargs: object) -> str:
            return completion

    monkeypatch.setitem(app.dependency_overrides, get_llm_provider, InvalidProvider)
    response = client.post(
        "/tickets/classify", json={"description": DESCRIPTION}, headers=user_headers
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "The answer provider is unavailable"}
    assert client.get("/tickets/", headers=user_headers).json() == []


def test_classification_propagates_retry_after(
    client: TestClient,
    user_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class RateLimitedProvider:
        name = "rate-limited"

        async def generate(self, **_kwargs: object) -> str:
            raise LlmProviderError("Private provider quota details", retry_after=20)

    monkeypatch.setitem(app.dependency_overrides, get_llm_provider, RateLimitedProvider)
    with caplog.at_level("INFO", logger="uvicorn.error.ai_support_desk"):
        response = client.post(
            "/tickets/classify", json={"description": DESCRIPTION}, headers=user_headers
        )
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "20"
    assert response.json() == {"detail": "The answer provider is unavailable"}
    event = json.loads(caplog.records[-1].getMessage())
    assert event["operation"] == "ticket_classification"
    assert event["provider"] == "rate-limited"
    assert event["outcome"] == "unavailable"
    assert event["retry_after"] == 20
    assert event["duration_ms"] >= 0
    assert DESCRIPTION not in caplog.text
    assert "Private provider quota details" not in caplog.text
