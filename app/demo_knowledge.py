from itertools import batched
from pathlib import Path
from secrets import token_urlsafe

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.ai.embedding_assets import EMBEDDING_MODEL_ID
from app.ai.embeddings import MAX_EMBEDDING_BATCH_SIZE, embed_passages
from app.core.config import get_database_url
from app.core.security import password_hasher
from app.db.session import SessionLocal
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.user import User
from app.services.document_chunking import iter_document_chunks
from app.services.document_extraction import extract_document_text

DEMO_OWNER = "demo-corpus-owner"
DEMO_DIR = Path(__file__).resolve().parents[1] / "demo" / "knowledge-base"
DEMO_FILES = ("vpn.md", "password.md")


def load_demo_knowledge(db: Session) -> list[str]:
    lookup = select(User).where(User.username == DEMO_OWNER).with_for_update()
    owner = db.scalar(lookup)
    if owner is None:
        db.execute(
            insert(User)
            .values(
                username=DEMO_OWNER,
                password_hash=password_hasher.hash(token_urlsafe(32)),
                role="user",
                is_active=False,
            )
            .on_conflict_do_nothing(index_elements=[User.username])
        )
        owner = db.execute(lookup).scalar_one()
    if owner.is_active or owner.role != "user":
        raise RuntimeError("The reserved demo document owner is already in use")

    previous = set(
        db.scalars(select(Document.filename).where(Document.uploaded_by_id == owner.id))
    )
    created = []
    media_type = "text/markdown"
    for source_name in DEMO_FILES:
        filename = f"demo-{source_name}"
        if filename in previous:
            continue
        content = (DEMO_DIR / source_name).read_bytes()
        text = extract_document_text(content, media_type)
        document = Document(
            filename=filename,
            media_type=media_type,
            size_bytes=len(content),
            content=content,
            extracted_text=text,
            uploaded_by_id=owner.id,
            is_published=True,
        )
        db.add(document)
        db.flush()
        chunks = enumerate(iter_document_chunks(text, media_type))
        for batch in batched(chunks, MAX_EMBEDDING_BATCH_SIZE):
            vectors = embed_passages([part.text for _, part in batch])
            db.add_all(
                DocumentChunk(
                    document_id=document.id,
                    chunk_index=index,
                    page_number=part.page_number,
                    text=part.text,
                    embedding=vector,
                    embedding_model=EMBEDDING_MODEL_ID,
                )
                for (index, part), vector in zip(batch, vectors, strict=True)
            )
        created.append(filename)
    return created


def main() -> None:
    if make_url(get_database_url()).host not in {"localhost", "127.0.0.1", "::1"}:
        raise SystemExit("Demo documents can only be loaded into local PostgreSQL")
    with SessionLocal.begin() as db:
        created = load_demo_knowledge(db)
    print(
        "Added: " + ", ".join(created) if created else "Demo documents already exist."
    )


if __name__ == "__main__":
    main()
