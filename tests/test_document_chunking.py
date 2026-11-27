from itertools import pairwise

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.document_chunking import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    TextChunk,
    iter_document_chunks,
    split_text,
)


@pytest.mark.parametrize("text", ["", " \n\t "])
def test_split_text_skips_empty_text(text: str) -> None:
    assert list(split_text(text)) == []


def test_split_text_prefers_paragraph_boundaries() -> None:
    paragraph = ("Первый абзац. " * 49).strip()
    text = f"{paragraph}\n\n{'Вторая часть. ' * 31}"
    first, second = split_text(text)
    assert first == paragraph
    assert "Вторая часть." in second


def test_split_text_preserves_words_and_overlaps() -> None:
    words = [f"строка{index:04d}" for index in range(260)]
    chunks = list(split_text(" ".join(words)))
    assert len(chunks) > 2
    assert all(len(chunk) <= CHUNK_SIZE for chunk in chunks)
    chunk_words = [chunk.split() for chunk in chunks]
    recovered_words = chunk_words[0].copy()

    for previous, current in pairwise(chunk_words):
        overlap = current.index(previous[-1]) + 1
        assert previous[-overlap:] == current[:overlap]
        assert len(" ".join(current[:overlap])) <= CHUNK_OVERLAP
        recovered_words.extend(current[overlap:])

    assert recovered_words == words


def test_split_text_handles_a_long_word() -> None:
    text = "".join(str(number) for number in range(1000))[: 2 * CHUNK_SIZE]
    step = CHUNK_SIZE - CHUNK_OVERLAP
    assert list(split_text(text)) == [
        text[:CHUNK_SIZE],
        text[step : step + CHUNK_SIZE],
        text[step * 2 :],
    ]


def test_pdf_page_boundaries_and_original_page_numbers() -> None:
    first_page = "а" * (CHUNK_SIZE + 10)
    chunks = list(
        iter_document_chunks(f"{first_page}\f \fТретья страница", "application/pdf")
    )
    assert chunks == [
        TextChunk(first_page[:CHUNK_SIZE], 1),
        TextChunk(first_page[CHUNK_SIZE - CHUNK_OVERLAP :], 1),
        TextChunk("Третья страница", 3),
    ]


@pytest.mark.parametrize("media_type", ["text/plain", "text/markdown"])
def test_text_documents_do_not_get_page_numbers(media_type: str) -> None:
    text = "# Инструкция\fСледующий раздел"
    assert list(iter_document_chunks(text, media_type)) == [TextChunk(text, None)]


def test_chunking_after_extraction_is_repeatable(
    client: TestClient, db: Session, admin_headers: dict[str, str]
) -> None:
    original = "# VPN\n\n" + "Перезапустить VPN-клиент. " * 200
    uploaded = client.post(
        "/documents/",
        files={"file": ("vpn.md", original.encode(), "text/markdown")},
        headers=admin_headers,
    )
    assert uploaded.status_code == 201
    document_id = uploaded.json()["id"]
    url = f"/documents/{document_id}/chunks"
    premature = client.post(url, headers=admin_headers)
    assert premature.status_code == 409
    assert (
        db.scalar(
            select(DocumentChunk.id).where(DocumentChunk.document_id == document_id)
        )
        is None
    )
    db.rollback()

    extracted = client.post(
        f"/documents/{document_id}/extract-text", headers=admin_headers
    )
    assert extracted.status_code == 200
    response = client.post(url, headers=admin_headers)
    assert response.status_code == 200
    statement = (
        select(DocumentChunk)
        .where(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index)
    )
    stored = db.scalars(statement).all()
    assert len(stored) > 1
    assert response.json() == {"document_id": document_id, "chunk_count": len(stored)}
    assert [chunk.chunk_index for chunk in stored] == list(range(len(stored)))
    assert [chunk.text for chunk in stored] == list(split_text(original))
    assert all(chunk.page_number is None for chunk in stored)
    stored_ids = [chunk.id for chunk in stored]
    db.rollback()

    retry = client.post(url, headers=admin_headers)
    assert retry.status_code == 200
    assert retry.json() == response.json()
    assert [chunk.id for chunk in db.scalars(statement)] == stored_ids


def test_chunks_are_linked_to_pdf_pages(
    client: TestClient, db: Session, admin_headers: dict[str, str]
) -> None:
    uploader_id = client.get("/auth/me", headers=admin_headers).json()["id"]
    document = Document(
        filename="guide.pdf",
        media_type="application/pdf",
        size_bytes=3,
        content=b"pdf",
        extracted_text="\fВторая страница\f\fЧетвёртая страница",
        uploaded_by_id=uploader_id,
    )
    db.add(document)
    db.flush()
    document_id = document.id
    db.commit()

    response = client.post(f"/documents/{document_id}/chunks", headers=admin_headers)
    assert response.status_code == 200
    assert response.json() == {"document_id": document_id, "chunk_count": 2}
    rows = db.execute(
        select(DocumentChunk.chunk_index, DocumentChunk.page_number, DocumentChunk.text)
        .where(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index)
    ).all()
    assert rows == [(0, 2, "Вторая страница"), (1, 4, "Четвёртая страница")]


def test_chunking_requires_admin(
    client: TestClient, admin_headers: dict[str, str], user_headers: dict[str, str]
) -> None:
    url = "/documents/999/chunks"
    assert client.post(url).status_code == 401
    assert client.post(url, headers=user_headers).status_code == 403
    assert client.post(url, headers=admin_headers).status_code == 404
