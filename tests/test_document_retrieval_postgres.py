import os
from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine, insert, update
from sqlalchemy.orm import Session

from app.ai import retrieval
from app.ai.embedding_assets import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL_ID
from app.models.document import Document
from app.models.document_chunk import DocumentChunk


def vector(first: float, second: float) -> list[float]:
    return [first, second] + [0.0] * (EMBEDDING_DIMENSIONS - 2)


def test_pgvector_ranks_sources_and_filters_by_model_and_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_url = os.getenv("TEST_POSTGRES_URL")
    if not database_url:
        pytest.skip(
            "Set TEST_POSTGRES_URL to a migrated PostgreSQL database with pgvector"
        )

    engine = create_engine(database_url, hide_parameters=True)
    try:
        assert engine.dialect.name == "postgresql"
        with engine.connect() as connection, connection.begin() as transaction:
            # The session-local tables shadow the persistent tables on this connection.
            connection.exec_driver_sql(
                "CREATE TEMP TABLE documents (LIKE public.documents) ON COMMIT DROP"
            )
            connection.exec_driver_sql(
                "CREATE TEMP TABLE document_chunks (LIKE public.document_chunks) ON COMMIT DROP"
            )
            connection.exec_driver_sql("SET LOCAL search_path TO pg_temp, public")
            connection.execute(
                insert(Document),
                [
                    {
                        "id": document_id,
                        "filename": filename,
                        "media_type": media_type,
                        "size_bytes": 1,
                        "content": b"x",
                        "uploaded_by_id": 1,
                        "created_at": datetime.now(UTC),
                        "is_published": is_published,
                    }
                    for document_id, filename, media_type, is_published in (
                        (1, "vpn.pdf", "application/pdf", True),
                        (2, "network.txt", "text/plain", True),
                        (3, "draft.txt", "text/plain", False),
                    )
                ],
            )
            test_chunks = (
                (9, 1, 0, 3, "Closest PDF fragment", vector(1, 0), EMBEDDING_MODEL_ID),
                (
                    7,
                    2,
                    0,
                    None,
                    "Closest TXT fragment",
                    vector(1, 0),
                    EMBEDDING_MODEL_ID,
                ),
                (
                    2,
                    2,
                    1,
                    None,
                    "Related fragment",
                    vector(0.8, 0.6),
                    EMBEDDING_MODEL_ID,
                ),
                (3, 1, 1, 4, "Inactive model", vector(1, 0), "old-model"),
                (4, 1, 2, 5, "Awaiting embedding", None, None),
                (5, 3, 0, None, "Closest draft", vector(1, 0), EMBEDDING_MODEL_ID),
            )
            connection.execute(
                insert(DocumentChunk),
                [
                    {
                        "id": chunk_id,
                        "document_id": doc_id,
                        "chunk_index": chunk_index,
                        "page_number": page_number,
                        "text": text,
                        "embedding": embedding,
                        "embedding_model": model,
                    }
                    for chunk_id, doc_id, chunk_index, page_number, text, embedding, model in test_chunks
                ],
            )
            monkeypatch.setattr(retrieval, "embed_query", lambda _query: vector(1, 0))
            with Session(bind=connection) as session:
                hits = retrieval.retrieve_document_chunks(
                    session, "VPN", 3, viewer_role="user"
                )
                assert [hit["chunk_id"] for hit in hits] == [7, 9, 2]
                assert [hit["cosine_distance"] for hit in hits] == pytest.approx(
                    [0, 0, 0.2]
                )
                assert hits[0]["page_number"] is None
                assert hits[1]["filename"] == "vpn.pdf"
                assert hits[1]["document_id"] == 1
                assert hits[1]["page_number"] == 3
                assert hits[1]["text"] == "Closest PDF fragment"
                limited = retrieval.retrieve_document_chunks(
                    session, "VPN", 1, viewer_role="user"
                )
                assert [hit["chunk_id"] for hit in limited] == [7]
                all_hits = retrieval.retrieve_document_chunks(
                    session, "VPN", 4, viewer_role="admin"
                )
                assert [hit["chunk_id"] for hit in all_hits] == [5, 7, 9, 2]

                def unpublish_before_ranking(_query: str) -> list[float]:
                    connection.execute(update(Document).values(is_published=False))
                    return vector(1, 0)

                monkeypatch.setattr(retrieval, "embed_query", unpublish_before_ranking)
                assert (
                    retrieval.retrieve_document_chunks(
                        session, "VPN", 3, viewer_role="user"
                    )
                    == []
                )
            transaction.rollback()
    finally:
        engine.dispose()
