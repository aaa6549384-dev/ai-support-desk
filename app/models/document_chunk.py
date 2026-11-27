from pgvector.sqlalchemy import VECTOR
from sqlalchemy import CheckConstraint, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.ai.embedding_assets import EMBEDDING_DIMENSIONS
from app.db.base import Base


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint(
            "document_id", "chunk_index", name="uq_document_chunks_document_index"
        ),
        CheckConstraint(
            "chunk_index >= 0", name="ck_document_chunks_nonnegative_index"
        ),
        CheckConstraint(
            "page_number IS NULL OR page_number >= 1",
            name="ck_document_chunks_positive_page",
        ),
        CheckConstraint("length(text) > 0", name="ck_document_chunks_nonempty_text"),
        CheckConstraint(
            "(embedding IS NULL) = (embedding_model IS NULL)",
            name="ck_document_chunks_embedding_model_pair",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey(
            "documents.id", name="fk_document_chunks_document_id", ondelete="CASCADE"
        )
    )
    chunk_index: Mapped[int]
    page_number: Mapped[int | None]
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float] | None] = mapped_column(
        VECTOR(EMBEDDING_DIMENSIONS), deferred=True
    )
    embedding_model: Mapped[str | None] = mapped_column(String(100))
