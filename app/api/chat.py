from fastapi import APIRouter, HTTPException, Request, Response, status
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.ai.embeddings import EmbeddingError
from app.ai.rag import NO_ANSWER, RAG_CONTEXT_LIMIT, generate_rag_answer
from app.ai.retrieval import has_indexed_document_chunks, retrieve_document_chunks
from app.api.dependencies import CurrentUser, DbSession
from app.api.llm import ConfiguredLlmProvider, observe_ai_operation
from app.models.user import UserRole
from app.schemas.chat import ChatRequest, ChatResponse, ChatSource, ChatStatus
from app.schemas.document import DocumentSearchHit

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.get("/status", response_model=ChatStatus)
def chat_status(response: Response, user: CurrentUser, db: DbSession) -> ChatStatus:
    response.headers["Cache-Control"] = "no-store"
    return ChatStatus(
        has_indexed_documents=has_indexed_document_chunks(db, viewer_role=user.role)
    )


def load_chat_context(
    db: Session, question: str, viewer_role: UserRole
) -> list[DocumentSearchHit]:
    try:
        rows = retrieve_document_chunks(
            db, question, RAG_CONTEXT_LIMIT, viewer_role=viewer_role
        )
        return [DocumentSearchHit.model_validate(row) for row in rows]
    finally:
        # Release the read transaction before waiting for the provider.
        db.rollback()


@router.post(
    "/ask",
    response_model=ChatResponse,
    description="Answer a question from accessible knowledge base fragments using the configured provider.",
    responses={
        503: {"description": "The embedding model or answer provider is unavailable"}
    },
)
async def ask(
    data: ChatRequest,
    request: Request,
    response: Response,
    user: CurrentUser,
    db: DbSession,
    provider: ConfiguredLlmProvider,
) -> ChatResponse:
    try:
        candidates = await run_in_threadpool(
            load_chat_context, db, data.question, user.role
        )
    except EmbeddingError as error:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(error)) from None

    with observe_ai_operation("rag_answer", provider):
        result = await generate_rag_answer(data.question, candidates, provider)

    sources = [
        ChatSource(
            document_id=source.document_id,
            chunk_id=source.chunk_id,
            filename=source.filename,
            page_number=source.page_number,
            url=request.url_for(
                "read_document_chunk",
                document_id=source.document_id,
                chunk_id=source.chunk_id,
            ).path,
        )
        for source in result.sources
    ]
    response.headers["Cache-Control"] = "no-store"
    return ChatResponse(
        answer=result.answer or NO_ANSWER,
        has_answer=result.answer is not None,
        sources=sources,
        provider=provider.name,
    )
