import re
from dataclasses import dataclass
from pathlib import PurePath
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy import func, insert, select
from sqlalchemy.orm import Session, load_only
from starlette.datastructures import UploadFile
from starlette.types import Message

from app.ai.embedding_assets import EMBEDDING_MODEL_ID
from app.ai.embeddings import MAX_EMBEDDING_BATCH_SIZE, EmbeddingError, embed_passages
from app.ai.retrieval import find_visible_document_chunk, retrieve_document_chunks
from app.api.dependencies import AdminUser, CurrentUser, DbSession
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.schemas.document import (
    DocumentChunkRead,
    DocumentChunksRead,
    DocumentEmbeddingsRead,
    DocumentListItem,
    DocumentRead,
    DocumentSearchHit,
    DocumentSearchRequest,
    DocumentTextRead,
    DocumentVisibilityUpdate,
)
from app.services.document_chunking import iter_document_chunks
from app.services.document_extraction import (
    DocumentExtractionError,
    extract_document_text,
)

router = APIRouter(prefix="/documents", tags=["Documents"])

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_FILE_BYTES + 64 * 1024
FILE_TYPES = {
    ".pdf": ("application/pdf",),
    ".txt": ("text/plain",),
    ".md": ("text/markdown", "text/plain", "text/x-markdown"),
    ".markdown": ("text/markdown", "text/plain", "text/x-markdown"),
}
PDF_HEADER = re.compile(rb"%PDF-(?:1\.[0-7]|2\.0)[\r\n]")
INVALID_FILENAME = re.compile(r"[/\\:\x00-\x1f\x7f]")
NON_TEXT_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class DocumentUpload:
    filename: str
    media_type: str
    content: bytes


def request_with_body_limit(request: Request) -> Request:
    bytes_received = 0

    async def receive() -> Message:
        nonlocal bytes_received
        message = await request.receive()
        if message["type"] == "http.request":
            bytes_received += len(message.get("body", b""))
            if bytes_received > MAX_REQUEST_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail="Multipart request is too large",
                )
        return message

    return Request(request.scope, receive=receive)


def validate_content(content: bytes, media_type: str) -> None:
    if media_type == "application/pdf":
        if not PDF_HEADER.match(content) or not content.rstrip(b" \t\r\n\f").endswith(
            b"%%EOF"
        ):
            raise HTTPException(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Invalid PDF signature"
            )
        return

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Text files must use UTF-8"
        ) from None
    if NON_TEXT_CHARACTERS.search(text) or text.startswith("%PDF-"):
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Invalid text content"
        )
    if not text.strip():
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Document is empty")


async def read_document_upload(request: Request, _admin: AdminUser) -> DocumentUpload:
    request_type = (
        request.headers.get("content-type", "").partition(";")[0].strip().lower()
    )
    if request_type != "multipart/form-data":
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Expected multipart/form-data"
        )

    bounded_request = request_with_body_limit(request)
    async with bounded_request.form(max_files=1, max_fields=0) as form:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, "Upload a file named 'file'"
            )

        filename = file.filename
        if not filename or len(filename) > 255 or INVALID_FILENAME.search(filename):
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, "Invalid filename"
            )

        media_types = FILE_TYPES.get(PurePath(filename).suffix.lower())
        declared_type = (file.content_type or "").partition(";")[0].strip().lower()
        if media_types is None or (
            declared_type not in media_types
            and declared_type not in ("", "application/octet-stream")
        ):
            raise HTTPException(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Expected PDF, TXT or Markdown"
            )

        content = await file.read(MAX_FILE_BYTES + 1)
        if len(content) > MAX_FILE_BYTES:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "File exceeds 5 MiB")
        if not content:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, "Document is empty"
            )
        validate_content(content, media_types[0])
        return DocumentUpload(filename, media_types[0], content)


@router.post(
    "/",
    response_model=DocumentRead,
    status_code=status.HTTP_201_CREATED,
    description="Upload one PDF, UTF-8 TXT or UTF-8 Markdown file (up to 5 MiB).",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["file"],
                        "properties": {"file": {"type": "string", "format": "binary"}},
                    }
                }
            },
        }
    },
)
def create_document(
    upload: Annotated[DocumentUpload, Depends(read_document_upload)],
    admin: AdminUser,
    db: DbSession,
) -> DocumentRead:
    document = Document(
        filename=upload.filename,
        media_type=upload.media_type,
        size_bytes=len(upload.content),
        content=upload.content,
        uploaded_by_id=admin.id,
    )
    db.add(document)
    db.flush()
    response = DocumentRead.model_validate(document)
    db.commit()
    return response


@router.get(
    "/",
    response_model=list[DocumentListItem],
    description="List document metadata and indexing progress for administrators.",
)
def list_documents(
    db: DbSession, _admin: AdminUser, response: Response
) -> list[DocumentListItem]:
    progress = (
        select(
            DocumentChunk.document_id,
            func.count(DocumentChunk.id).label("chunk_count"),
            func.count(DocumentChunk.id)
            .filter(DocumentChunk.embedding_model == EMBEDDING_MODEL_ID)
            .label("indexed_chunks"),
        )
        .group_by(DocumentChunk.document_id)
        .subquery()
    )
    statement = (
        select(
            Document.id,
            Document.filename,
            Document.media_type,
            Document.size_bytes,
            Document.uploaded_by_id,
            Document.created_at,
            Document.is_published,
            func.coalesce(progress.c.chunk_count, 0).label("chunk_count"),
            func.coalesce(progress.c.indexed_chunks, 0).label("indexed_chunks"),
        )
        .outerjoin(progress, progress.c.document_id == Document.id)
        .order_by(Document.id.desc())
    )
    response.headers["Cache-Control"] = "no-store"
    return [
        DocumentListItem.model_validate(row) for row in db.execute(statement).mappings()
    ]


def get_document_for_update(document_id: int, db: Session) -> Document:
    document = db.get(Document, document_id, with_for_update=True)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return document


@router.patch(
    "/{document_id}/visibility",
    response_model=DocumentRead,
    description="Publish a document for authenticated users or return it to draft status.",
    responses={404: {"description": "Document not found"}},
)
def update_document_visibility(
    document_id: int, data: DocumentVisibilityUpdate, _admin: AdminUser, db: DbSession
) -> DocumentRead:
    document = get_document_for_update(document_id, db)
    document.is_published = data.is_published
    response = DocumentRead.model_validate(document)
    db.commit()
    return response


@router.post(
    "/{document_id}/extract-text",
    response_model=DocumentTextRead,
    description="Extract and save text for a stored document. PDF pages are separated by form feeds.",
    responses={
        404: {"description": "Document not found"},
        422: {"description": "Text could not be extracted"},
    },
)
def extract_text(
    document_id: int, response: Response, _admin: AdminUser, db: DbSession
) -> DocumentTextRead:
    # Concurrent requests for the same document share the first successful extraction.
    document = get_document_for_update(document_id, db)

    text = document.extracted_text
    if text is None:
        try:
            text = extract_document_text(document.content, document.media_type)
        except DocumentExtractionError as error:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)
            ) from None
        document.extracted_text = text
        db.commit()

    response.headers["Cache-Control"] = "no-store"
    return DocumentTextRead(document_id=document_id, text=text)


@router.post(
    "/{document_id}/chunks",
    response_model=DocumentChunksRead,
    description="Split extracted text into chunks and store them with their source pages.",
    responses={
        404: {"description": "Document not found"},
        409: {"description": "The document text must be extracted first"},
    },
)
def create_document_chunks(
    document_id: int, _admin: AdminUser, db: DbSession
) -> DocumentChunksRead:
    document = get_document_for_update(document_id, db)
    stored_count = db.scalar(
        select(func.count(DocumentChunk.id)).where(
            DocumentChunk.document_id == document_id
        )
    )
    if stored_count:
        return DocumentChunksRead(document_id=document_id, chunk_count=stored_count)

    text = document.extracted_text
    if text is None:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Extract document text before chunking"
        )

    chunks = [
        {
            "document_id": document_id,
            "chunk_index": index,
            "page_number": chunk.page_number,
            "text": chunk.text,
        }
        for index, chunk in enumerate(iter_document_chunks(text, document.media_type))
    ]
    if chunks:
        db.execute(insert(DocumentChunk), chunks)
        db.commit()

    return DocumentChunksRead(document_id=document_id, chunk_count=len(chunks))


@router.post(
    "/{document_id}/embeddings",
    response_model=DocumentEmbeddingsRead,
    description="Embed one batch of stored chunks. Repeat while remaining_chunks is greater than zero.",
    responses={
        404: {"description": "Document not found"},
        409: {"description": "The document must be split into chunks first"},
        503: {"description": "The local embedding model could not encode the batch"},
    },
)
def create_document_embeddings(
    document_id: int,
    _admin: AdminUser,
    db: DbSession,
    batch_size: Annotated[
        int, Query(ge=1, le=MAX_EMBEDDING_BATCH_SIZE)
    ] = MAX_EMBEDDING_BATCH_SIZE,
) -> DocumentEmbeddingsRead:
    get_document_for_update(document_id, db)
    document_chunks = DocumentChunk.document_id == document_id
    needs_embedding = DocumentChunk.embedding_model.is_distinct_from(EMBEDDING_MODEL_ID)
    total, pending = db.execute(
        select(
            func.count(DocumentChunk.id),
            func.count(DocumentChunk.id).filter(needs_embedding),
        ).where(document_chunks)
    ).one()
    if total == 0:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Split the document into chunks first"
        )

    chunks = []
    if pending:
        chunks = db.scalars(
            select(DocumentChunk)
            .options(load_only(DocumentChunk.id, DocumentChunk.text))
            .where(document_chunks, needs_embedding)
            .order_by(DocumentChunk.chunk_index)
            .limit(batch_size)
        ).all()
        try:
            vectors = embed_passages([chunk.text for chunk in chunks])
            if len(vectors) != len(chunks):
                raise EmbeddingError("Unexpected number of embeddings")
        except EmbeddingError as error:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, str(error)
            ) from None
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk.embedding = vector
            chunk.embedding_model = EMBEDDING_MODEL_ID
        db.commit()

    return DocumentEmbeddingsRead(
        document_id=document_id,
        model=EMBEDDING_MODEL_ID,
        processed_chunks=len(chunks),
        remaining_chunks=pending - len(chunks),
    )


@router.post(
    "/search",
    response_model=list[DocumentSearchHit],
    description="Search published documents by ascending cosine distance. Admins can also search drafts.",
    responses={
        503: {"description": "The local embedding model could not encode the query"}
    },
)
def search_documents(
    data: DocumentSearchRequest, response: Response, user: CurrentUser, db: DbSession
) -> list[DocumentSearchHit]:
    try:
        rows = retrieve_document_chunks(
            db, data.query, data.limit, viewer_role=user.role
        )
    except EmbeddingError as error:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(error)) from None

    response.headers["Cache-Control"] = "no-store"
    return [DocumentSearchHit.model_validate(row) for row in rows]


@router.get(
    "/{document_id}/chunks/{chunk_id}",
    response_model=DocumentChunkRead,
    responses={404: {"description": "Source fragment not found"}},
)
def read_document_chunk(
    document_id: int,
    chunk_id: int,
    response: Response,
    user: CurrentUser,
    db: DbSession,
) -> DocumentChunkRead:
    row = find_visible_document_chunk(db, document_id, chunk_id, viewer_role=user.role)
    if row is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            "Source fragment not found",
            headers={"Cache-Control": "no-store"},
        )
    response.headers["Cache-Control"] = "no-store"
    return DocumentChunkRead.model_validate(row)
