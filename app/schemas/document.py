from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints

SearchQueryText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=1000, pattern=r"^[^\x00]+$"
    ),
]


class DocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    media_type: str
    size_bytes: int
    uploaded_by_id: int
    created_at: datetime
    is_published: bool


class DocumentListItem(DocumentRead):
    chunk_count: int
    indexed_chunks: int


class DocumentVisibilityUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_published: StrictBool


class DocumentTextRead(BaseModel):
    document_id: int
    text: str


class DocumentChunksRead(BaseModel):
    document_id: int
    chunk_count: int


class DocumentEmbeddingsRead(BaseModel):
    document_id: int
    model: str
    processed_chunks: int
    remaining_chunks: int


class DocumentSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: SearchQueryText
    limit: int = Field(default=5, ge=1, le=20)


class DocumentChunkRead(BaseModel):
    chunk_id: int
    document_id: int
    filename: str
    chunk_index: int
    page_number: int | None = Field(
        description="One-based PDF page. Null for text documents."
    )
    text: str


class DocumentSearchHit(DocumentChunkRead):
    cosine_distance: float = Field(description="Lower distance means a closer match.")
