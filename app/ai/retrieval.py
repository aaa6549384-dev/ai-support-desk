from collections.abc import Sequence

from sqlalchemy import Select, select
from sqlalchemy.engine import RowMapping
from sqlalchemy.orm import Session

from app.ai.embedding_assets import EMBEDDING_MODEL_ID
from app.ai.embeddings import embed_query
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.user import UserRole


def _visible_chunks(
    viewer_role: UserRole,
) -> Select[tuple[int, int, str, int, int | None, str]]:
    statement = select(
        DocumentChunk.id.label("chunk_id"),
        DocumentChunk.document_id,
        Document.filename,
        DocumentChunk.chunk_index,
        DocumentChunk.page_number,
        DocumentChunk.text,
    ).join(Document, Document.id == DocumentChunk.document_id)
    if viewer_role != "admin":
        statement = statement.where(Document.is_published.is_(True))
    return statement


def find_visible_document_chunk(
    db: Session, document_id: int, chunk_id: int, *, viewer_role: UserRole
) -> RowMapping | None:
    statement = _visible_chunks(viewer_role).where(
        DocumentChunk.document_id == document_id, DocumentChunk.id == chunk_id
    )
    return db.execute(statement).mappings().one_or_none()


def _visible_indexed_chunks(
    viewer_role: UserRole,
) -> Select[tuple[int, int, str, int, int | None, str]]:
    return _visible_chunks(viewer_role).where(
        DocumentChunk.embedding_model == EMBEDDING_MODEL_ID,
        DocumentChunk.embedding.is_not(None),
    )


def has_indexed_document_chunks(db: Session, *, viewer_role: UserRole) -> bool:
    candidates = _visible_indexed_chunks(viewer_role)
    return bool(
        db.scalar(select(candidates.with_only_columns(DocumentChunk.id).exists()))
    )


def retrieve_document_chunks(
    db: Session, query: str, limit: int, *, viewer_role: UserRole
) -> Sequence[RowMapping]:
    if not has_indexed_document_chunks(db, viewer_role=viewer_role):
        return []

    candidates = _visible_indexed_chunks(viewer_role)
    embedding = embed_query(query)
    distance = DocumentChunk.embedding.cosine_distance(embedding).label(
        "cosine_distance"
    )
    statement = (
        candidates.add_columns(distance)
        .order_by(distance, DocumentChunk.id)
        .limit(limit)
    )
    return db.execute(statement).mappings().all()
