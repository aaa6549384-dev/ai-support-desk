from io import BytesIO

from pypdf import PdfReader, apply_configuration
from pypdf.errors import DependencyError, LimitReachedError, PyPdfError

PDF_PAGE_SEPARATOR = "\f"
MAX_PDF_PAGES = 200
MAX_PDF_STREAM_BYTES = 4 * 1024 * 1024
MAX_PDF_TEXT_CHARS = 1_000_000


class DocumentExtractionError(Exception):
    """Raised when the saved document cannot be converted to text."""


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def extract_pdf_text(content: bytes) -> str:
    pages: list[str] = []
    text_length = 0

    try:
        # A small PDF can contain much larger decoded streams. Apply limits only to this reader.
        with (
            apply_configuration(
                page_tree_maximum_page_entries=MAX_PDF_PAGES,
                array_based_stream_maximum_output_length=MAX_PDF_STREAM_BYTES,
                lzw_maximum_output_length=MAX_PDF_STREAM_BYTES,
                run_length_maximum_output_length=MAX_PDF_STREAM_BYTES,
                zlib_maximum_output_length=MAX_PDF_STREAM_BYTES,
                stream_decoding_work_maximum_length=32 * 1024 * 1024,
            ),
            BytesIO(content) as stream,
            PdfReader(
                stream, strict=True, xref_stream_maximum_entries=100_000
            ) as reader,
        ):
            if reader.is_encrypted:
                raise DocumentExtractionError("Encrypted PDF files are not supported")

            for page in reader.pages:
                page_contents = page.get_contents()
                if page_contents is None:
                    pages.append("")
                    continue
                if len(page_contents.get_data()) > MAX_PDF_STREAM_BYTES:
                    raise DocumentExtractionError("PDF exceeds processing limits")

                page_text = normalize_newlines(page.extract_text())
                page_text = (
                    page_text.replace("\x00", "")
                    .replace(PDF_PAGE_SEPARATOR, "\n")
                    .strip()
                )
                text_length += len(page_text)
                if text_length > MAX_PDF_TEXT_CHARS:
                    raise DocumentExtractionError("PDF exceeds processing limits")
                pages.append(page_text)
    except (LimitReachedError, RecursionError):
        raise DocumentExtractionError("PDF exceeds processing limits") from None
    except (DependencyError, NotImplementedError):
        raise DocumentExtractionError("PDF uses an unsupported encoding") from None
    except (PyPdfError, IndexError, KeyError, TypeError, ValueError):
        raise DocumentExtractionError("Could not read PDF text") from None

    text = PDF_PAGE_SEPARATOR.join(pages)
    if not text.strip():
        raise DocumentExtractionError("PDF contains no extractable text")
    return text


def extract_document_text(content: bytes, media_type: str) -> str:
    if media_type == "application/pdf":
        return extract_pdf_text(content)
    if media_type not in ("text/plain", "text/markdown"):
        raise DocumentExtractionError("Unsupported document type")

    try:
        text = normalize_newlines(content.decode("utf-8-sig"))
    except UnicodeDecodeError:
        raise DocumentExtractionError("Text files must use UTF-8") from None
    if "\x00" in text:
        raise DocumentExtractionError("Invalid text content")
    if not text.strip():
        raise DocumentExtractionError("Document contains no extractable text")
    return text
