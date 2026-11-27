from collections.abc import Sequence

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.embedding_assets import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL_ID
from app.api import documents
from app.models.document import Document
from app.models.document_chunk import DocumentChunk


def save_document(
    client: TestClient,
    db: Session,
    admin_headers: dict[str, str],
    passages: Sequence[str],
) -> int:
    uploader_id = client.get("/auth/me", headers=admin_headers).json()["id"]
    document = Document(
        filename="guide.txt",
        media_type="text/plain",
        content=b"VPN",
        size_bytes=3,
        uploaded_by_id=uploader_id,
    )
    db.add(document)
    db.flush()
    document_id = document.id
    db.add_all(
        DocumentChunk(document_id=document_id, chunk_index=index, text=passage)
        for index, passage in enumerate(passages)
    )
    db.commit()
    return document_id


def test_embeddings_are_saved_in_batches_and_reused(
    client: TestClient,
    db: Session,
    admin_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    passages = ["Подключение к VPN", "Сброс пароля", "Подключение к Wi-Fi"]
    document_id = save_document(client, db, admin_headers, passages)
    inputs = []

    def encode(texts: Sequence[str]) -> list[list[float]]:
        inputs.append(list(texts))
        return [
            [float(i == passages.index(text)) for i in range(EMBEDDING_DIMENSIONS)]
            for text in texts
        ]

    monkeypatch.setattr(documents, "embed_passages", encode)
    url = f"/documents/{document_id}/embeddings?batch_size=2"
    for processed, remaining in ((2, 1), (1, 0), (0, 0)):
        response = client.post(url, headers=admin_headers)
        assert response.status_code == 200
        assert response.json() == {
            "document_id": document_id,
            "model": EMBEDDING_MODEL_ID,
            "processed_chunks": processed,
            "remaining_chunks": remaining,
        }
    assert inputs == [passages[:2], passages[2:]]

    rows = db.execute(
        select(DocumentChunk.embedding, DocumentChunk.embedding_model)
        .where(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index)
    ).all()
    assert len(rows) == len(passages)
    for index, (vector, model) in enumerate(rows):
        assert model == EMBEDDING_MODEL_ID
        assert vector is not None
        assert len(vector) == EMBEDDING_DIMENSIONS
        assert vector[index] == 1.0


def test_failed_embedding_batch_preserves_saved_progress(
    client: TestClient,
    db: Session,
    admin_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = save_document(client, db, admin_headers, ["VPN", "Wi-Fi", "Password"])
    url = f"/documents/{document_id}/embeddings"
    valid_vector = [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)
    monkeypatch.setattr(documents, "embed_passages", lambda _: [valid_vector])
    assert client.post(url + "?batch_size=1", headers=admin_headers).status_code == 200

    # The encoder returned only one vector for a batch containing two chunks.
    failed = client.post(url, headers=admin_headers)
    assert failed.status_code == 503
    stored = db.scalars(
        select(DocumentChunk.embedding_model)
        .where(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index)
    ).all()
    assert stored == [EMBEDDING_MODEL_ID, None, None]


def test_missing_model_returns_503(
    client: TestClient,
    db: Session,
    admin_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL_DIR", str(tmp_path))
    document_id = save_document(client, db, admin_headers, ["VPN"])
    response = client.post(
        f"/documents/{document_id}/embeddings", headers=admin_headers
    )
    assert response.status_code == 503
    assert "app.ai.embedding_assets" in response.json()["detail"]


def test_embeddings_require_an_admin_and_chunks(
    client: TestClient,
    db: Session,
    admin_headers: dict[str, str],
    user_headers: dict[str, str],
) -> None:
    document_id = save_document(client, db, admin_headers, [])
    url = f"/documents/{document_id}/embeddings"
    assert client.post(url).status_code == 401
    assert client.post(url, headers=user_headers).status_code == 403
    assert client.post(url, headers=admin_headers).status_code == 409
    assert client.post(url + "?batch_size=9", headers=admin_headers).status_code == 422
    assert (
        client.post("/documents/999/embeddings", headers=admin_headers).status_code
        == 404
    )
