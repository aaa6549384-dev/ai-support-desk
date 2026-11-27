import json

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.ai.embedding_assets import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL_ID
from app.ai.providers import factory
from app.ai.providers.base import LlmProviderError
from app.ai.providers.gemini import GeminiLlmProvider
from app.ai.providers.groq import GroqLlmProvider
from app.ai.rag import NO_ANSWER
from app.api import chat, llm
from app.main import app
from app.models.document_chunk import DocumentChunk
from app.models.user import UserRole


@pytest.fixture
def indexed_draft(
    client: TestClient, db: Session, admin_headers: dict[str, str]
) -> dict[str, object]:
    upload = client.post(
        "/documents/",
        files={"file": ("vpn.txt", b"Restart the VPN client.", "text/plain")},
        headers=admin_headers,
    )
    assert upload.status_code == 201
    chunk = DocumentChunk(
        document_id=upload.json()["id"],
        chunk_index=0,
        text="Restart the VPN client.",
        embedding=[1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1),
        embedding_model=EMBEDDING_MODEL_ID,
    )
    db.add(chunk)
    db.flush()
    source = {
        "document_id": chunk.document_id,
        "chunk_id": chunk.id,
        "filename": "vpn.txt",
        "chunk_index": 0,
        "page_number": None,
        "text": chunk.text,
    }
    db.commit()
    return source


def test_chat_returns_a_live_source_link(
    client: TestClient,
    admin_headers: dict[str, str],
    user_headers: dict[str, str],
    indexed_draft: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id, chunk_id = indexed_draft["document_id"], indexed_draft["chunk_id"]
    visibility_url = f"/documents/{document_id}/visibility"
    assert (
        client.patch(
            visibility_url, json={"is_published": True}, headers=admin_headers
        ).status_code
        == 200
    )

    def retrieve(
        _db: Session, query: str, limit: int, *, viewer_role: UserRole
    ) -> list[dict[str, object]]:
        assert (query, limit, viewer_role) == ("Как восстановить VPN?", 5, "user")
        return [{**indexed_draft, "cosine_distance": 0.1}]

    monkeypatch.setattr(chat, "retrieve_document_chunks", retrieve)
    response = client.post(
        "/chat/ask", json={"question": " Как восстановить VPN? "}, headers=user_headers
    )
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    source_url = f"/documents/{document_id}/chunks/{chunk_id}"
    assert response.json() == {
        "answer": indexed_draft["text"],
        "has_answer": True,
        "provider": "fake",
        "sources": [
            {
                "document_id": document_id,
                "chunk_id": chunk_id,
                "filename": indexed_draft["filename"],
                "page_number": None,
                "url": source_url,
            }
        ],
    }
    assert client.get(source_url).status_code == 401
    source_read = client.get(source_url, headers=user_headers)
    assert source_read.status_code == 200
    assert source_read.json() == indexed_draft
    assert source_read.headers["Cache-Control"] == "no-store"
    assert (
        client.get(
            f"/documents/999/chunks/{chunk_id}", headers=user_headers
        ).status_code
        == 404
    )

    assert (
        client.patch(
            visibility_url, json={"is_published": False}, headers=admin_headers
        ).status_code
        == 200
    )
    assert client.get(source_url, headers=user_headers).status_code == 404
    assert client.get(source_url, headers=admin_headers).status_code == 200


def test_chat_keeps_drafts_out_of_the_provider_context(
    client: TestClient,
    user_headers: dict[str, str],
    indexed_draft: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class UnusedProvider:
        name = "test"

        async def generate(self, **_prompts: str) -> str:
            pytest.fail(
                "The provider must not be called for a user who can only see drafts"
            )

    monkeypatch.setitem(app.dependency_overrides, llm.get_llm_provider, UnusedProvider)
    response = client.post("/chat/ask", json={"question": "VPN?"}, headers=user_headers)

    assert response.status_code == 200
    assert response.json() == {
        "answer": NO_ANSWER,
        "has_answer": False,
        "sources": [],
        "provider": "test",
    }


def test_chat_requires_authentication_and_a_question(
    client: TestClient, user_headers: dict[str, str]
) -> None:
    assert client.post("/chat/ask", json={"question": "VPN?"}).status_code == 401
    assert (
        client.post(
            "/chat/ask", json={"question": " \n "}, headers=user_headers
        ).status_code
        == 422
    )


def test_chat_status_respects_visibility_and_the_active_embedding_model(
    client: TestClient,
    db: Session,
    admin_headers: dict[str, str],
    user_headers: dict[str, str],
    indexed_draft: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "")
    assert client.get("/chat/status").status_code == 401
    user_status = client.get("/chat/status", headers=user_headers)
    assert user_status.status_code == 200
    assert user_status.headers["cache-control"] == "no-store"
    assert user_status.json() == {"has_indexed_documents": False}
    assert client.get("/chat/status", headers=admin_headers).json() == {
        "has_indexed_documents": True
    }
    document_id = indexed_draft["document_id"]
    assert (
        client.patch(
            f"/documents/{document_id}/visibility",
            json={"is_published": True},
            headers=admin_headers,
        ).status_code
        == 200
    )
    assert client.get("/chat/status", headers=user_headers).json() == {
        "has_indexed_documents": True
    }
    chunk = db.get(DocumentChunk, indexed_draft["chunk_id"])
    assert chunk is not None
    chunk.embedding_model = "old-model"
    db.commit()
    assert client.get("/chat/status", headers=user_headers).json() == {
        "has_indexed_documents": False
    }


def test_chat_sanitizes_provider_failures(
    client: TestClient,
    user_headers: dict[str, str],
    indexed_draft: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class UnavailableProvider:
        name = "test"

        async def generate(self, **_prompts: str) -> str:
            raise LlmProviderError(
                "Unexpected private gateway details", retry_after=120
            )

    def retrieve(*_args: object, **_kwargs: object) -> list[dict[str, object]]:
        return [{**indexed_draft, "cosine_distance": 0.1}]

    monkeypatch.setattr(chat, "retrieve_document_chunks", retrieve)
    monkeypatch.setitem(
        app.dependency_overrides, llm.get_llm_provider, UnavailableProvider
    )
    response = client.post("/chat/ask", json={"question": "VPN?"}, headers=user_headers)
    assert response.status_code == 503
    assert response.json() == {"detail": "The answer provider is unavailable"}
    assert response.headers["Retry-After"] == "120"


@pytest.mark.parametrize("provider_name", ["Groq", "Gemini"])
def test_external_provider_requires_a_key(
    client: TestClient,
    user_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    provider_name: str,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", provider_name.lower())
    response = client.post("/chat/ask", json={"question": "VPN?"}, headers=user_headers)
    assert response.status_code == 503
    assert response.json() == {
        "detail": f"{provider_name.upper()}_API_KEY is required to use {provider_name}"
    }


@pytest.mark.parametrize("provider_class", [GroqLlmProvider, GeminiLlmProvider])
def test_chat_uses_configured_provider_with_mock_transport(
    client: TestClient,
    admin_headers: dict[str, str],
    user_headers: dict[str, str],
    indexed_draft: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    provider_class: type[GroqLlmProvider] | type[GeminiLlmProvider],
) -> None:
    document_id = indexed_draft["document_id"]
    assert (
        client.patch(
            f"/documents/{document_id}/visibility",
            json={"is_published": True},
            headers=admin_headers,
        ).status_code
        == 200
    )
    monkeypatch.setenv("LLM_PROVIDER", provider_class.name)
    monkeypatch.setenv(f"{provider_class.name.upper()}_API_KEY", "test-key")

    def retrieve(
        _db: Session, _query: str, _limit: int, *, viewer_role: UserRole
    ) -> list[dict[str, object]]:
        assert viewer_role == "user"
        return [{**indexed_draft, "cosine_distance": 0.1}]

    def handle(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        content = '{"answer":"Перезапустите VPN-клиент.","source_ids":[1]}'
        if provider_class is GroqLlmProvider:
            assert request.headers["Authorization"] == "Bearer test-key"
            prompt = payload["messages"][1]["content"]
            completion = {
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}]
            }
        else:
            assert request.headers["x-goog-api-key"] == "test-key"
            prompt = payload["contents"][0]["parts"][0]["text"]
            completion = {
                "candidates": [
                    {"content": {"parts": [{"text": content}]}, "finishReason": "STOP"}
                ]
            }
        assert json.loads(prompt) == {
            "question": "VPN?",
            "sources": [{"id": 1, "text": indexed_draft["text"]}],
        }
        return httpx.Response(200, json=completion)

    monkeypatch.setattr(chat, "retrieve_document_chunks", retrieve)
    monkeypatch.setattr(
        factory,
        provider_class.__name__,
        lambda api_key: provider_class(api_key, transport=httpx.MockTransport(handle)),
    )
    response = client.post("/chat/ask", json={"question": "VPN?"}, headers=user_headers)
    assert response.status_code == 200
    result = response.json()
    assert result["provider"] == provider_class.name
    assert result["has_answer"] is True
    assert result["answer"] == "Перезапустите VPN-клиент."
    assert result["sources"][0]["document_id"] == document_id
