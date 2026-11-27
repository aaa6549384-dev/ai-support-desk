from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from app.services.document_extraction import PDF_PAGE_SEPARATOR

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
MIN_CHUNK_SIZE = CHUNK_SIZE * 3 // 4


@dataclass(frozen=True)
class TextChunk:
    text: str
    page_number: int | None


def find_chunk_end(text: str, start: int, limit: int) -> int:
    minimum = start + MIN_CHUNK_SIZE
    for separator in ("\n\n", "\n"):
        end = text.rfind(separator, minimum, limit)
        if end != -1:
            return end

    for end in range(limit - 1, minimum - 1, -1):
        if text[end].isspace():
            return end

    return limit


def split_text(text: str) -> Iterator[str]:
    text = text.strip()
    start = 0
    while start < len(text):
        limit = min(start + CHUNK_SIZE, len(text))
        end = limit if limit == len(text) else find_chunk_end(text, start, limit)
        chunk = text[start:end].strip()
        if chunk:
            yield chunk
        if end == len(text):
            break

        start = end - CHUNK_OVERLAP
        if not (text[start - 1].isspace() or text[start].isspace()):
            # If overlap starts within a word, prefer a nearby word boundary.
            for boundary in range(start, start + CHUNK_OVERLAP // 2):
                if text[boundary].isspace():
                    start = boundary + 1
                    break


def iter_document_chunks(text: str, media_type: str) -> Iterator[TextChunk]:
    pages: Iterable[tuple[int | None, str]] = ((None, text),)
    if media_type == "application/pdf":
        pages = enumerate(text.split(PDF_PAGE_SEPARATOR), start=1)

    for page_number, page_text in pages:
        for chunk in split_text(page_text):
            yield TextChunk(text=chunk, page_number=page_number)
