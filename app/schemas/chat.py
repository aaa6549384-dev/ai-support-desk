from pydantic import BaseModel, ConfigDict

from app.schemas.document import SearchQueryText


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: SearchQueryText


class ChatStatus(BaseModel):
    has_indexed_documents: bool


class ChatSource(BaseModel):
    document_id: int
    chunk_id: int
    filename: str
    page_number: int | None
    url: str


class ChatResponse(BaseModel):
    answer: str
    has_answer: bool
    sources: list[ChatSource]
    provider: str
