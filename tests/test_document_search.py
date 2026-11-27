import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.ai import retrieval
from app.ai.embedding_assets import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL_ID
from app.ai.embeddings import EmbeddingError
from app.api import documents
from app.models.document_chunk import DocumentChunk
from app.models.user import UserRole


def test_search_returns_sources_and_disables_caching(
    client: TestClient, user_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hit = {
        "chunk_id": 12,
        "document_id": 4,
        "filename": "vpn.pdf",
        "chunk_index": 0,
        "page_number": 3,
        "text": "Перезапустите VPN-клиент.",
        "cosine_distance": 0.12,
    }

    def retrieve(
        _db: Session, query: str, limit: int, *, viewer_role: UserRole
    ) -> list[dict[str, object]]:
        assert query == "Как восстановить VPN?"
        assert limit == 2
        assert viewer_role == "user"
        return [hit]

    monkeypatch.setattr(documents, "retrieve_document_chunks", retrieve)
    response = client.post(
        "/documents/search",
        json={"query": "  Как восстановить VPN?  ", "limit": 2},
        headers=user_headers,
    )
    assert response.status_code == 200
    assert response.json() == [hit]
    assert response.headers["Cache-Control"] == "no-store"


def test_empty_search_does_not_load_the_model(
    client: TestClient, admin_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_encode(_query: str) -> list[float]:
        pytest.fail("The model should not run when there are no indexed fragments")

    monkeypatch.setattr(retrieval, "embed_query", forbidden_encode)
    response = client.post(
        "/documents/search", json={"query": "VPN"}, headers=admin_headers
    )
    assert response.status_code == 200
    assert response.json() == []


def test_search_requires_authentication(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_retrieve(*_args: object, **_kwargs: object) -> None:
        pytest.fail("The search service must not run without an authenticated user")

    monkeypatch.setattr(documents, "retrieve_document_chunks", forbidden_retrieve)
    payload = {"query": "VPN"}
    assert client.post("/documents/search", json=payload).status_code == 401


def test_search_skips_encoding_when_only_drafts_are_indexed(
    client: TestClient,
    db: Session,
    admin_headers: dict[str, str],
    user_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upload = client.post(
        "/documents/",
        files={"file": ("internal.txt", b"Internal VPN guide", "text/plain")},
        headers=admin_headers,
    )
    assert upload.status_code == 201
    db.add(
        DocumentChunk(
            document_id=upload.json()["id"],
            chunk_index=0,
            text="Internal VPN guide",
            embedding=[1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1),
            embedding_model=EMBEDDING_MODEL_ID,
        )
    )
    db.commit()

    def forbidden_encode(_query: str) -> list[float]:
        pytest.fail("Drafts must be excluded before deciding whether to encode")

    monkeypatch.setattr(retrieval, "embed_query", forbidden_encode)
    response = client.post(
        "/documents/search", json={"query": "VPN"}, headers=user_headers
    )
    assert response.status_code == 200
    assert response.json() == []


@pytest.mark.parametrize(
    "payload",
    [
        {"query": " \n "},
        {"query": "x" * 1001},
        {"query": "VPN\x00"},
        {"query": "VPN", "limit": 0},
        {"query": "VPN", "limit": 21},
    ],
)
def test_invalid_search_payload(
    client: TestClient, admin_headers: dict[str, str], payload: dict[str, object]
) -> None:
    response = client.post("/documents/search", json=payload, headers=admin_headers)
    assert response.status_code == 422


def test_search_returns_503_if_model_fails(
    client: TestClient, admin_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(*_args: object, **_kwargs: object) -> None:
        raise EmbeddingError("Could not load the local embedding model")

    monkeypatch.setattr(documents, "retrieve_document_chunks", unavailable)
    response = client.post(
        "/documents/search", json={"query": "VPN"}, headers=admin_headers
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "Could not load the local embedding model"}
