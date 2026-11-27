from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from sqlalchemy.orm import Session

from app.api import documents
from app.models.document import Document
from app.services import document_extraction

PDF_TEXT = b"BT /F1 12 Tf 20 100 Td (Reset the VPN connection.) Tj ET"
PDF_IMAGE = b"q 1 0 0 1 0 0 cm BI /W 1 /H 1 /BPC 8 /CS /G ID \x80 EI Q"


def make_pdf(*page_contents: bytes, encrypted: bool = False) -> bytes:
    writer = PdfWriter()
    for contents in page_contents:
        page = writer.add_blank_page(width=200, height=200)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        if contents:
            stream = DecodedStreamObject()
            stream.set_data(contents)
            page.replace_contents(stream.flate_encode())
    if encrypted:
        writer.encrypt("test-pdf-password")
    with BytesIO() as output:
        writer.write(output)
        return output.getvalue()


def upload(
    client: TestClient,
    admin_headers: dict[str, str],
    filename: str,
    content: bytes,
    media_type: str,
) -> int:
    response = client.post(
        "/documents/",
        files={"file": (filename, content, media_type)},
        headers=admin_headers,
    )
    assert response.status_code == 201
    assert "extracted_text" not in response.json()
    return response.json()["id"]


@pytest.mark.parametrize(
    "filename, media_type, text",
    [
        ("guide.txt", "text/plain", "Инструкция\nПерезапустить VPN\n"),
        ("guide.md", "text/markdown", "# VPN\n\n- Перезапустить клиент\n"),
    ],
)
def test_extract_text_and_markdown(
    client: TestClient,
    db: Session,
    admin_headers: dict[str, str],
    filename: str,
    media_type: str,
    text: str,
) -> None:
    original = text.replace("\n", "\r\n").encode("utf-8-sig")
    document_id = upload(client, admin_headers, filename, original, media_type)
    response = client.post(
        f"/documents/{document_id}/extract-text", headers=admin_headers
    )
    assert response.status_code == 200
    assert response.json() == {"document_id": document_id, "text": text}
    assert response.headers["Cache-Control"] == "no-store"
    document = db.get(Document, document_id)
    assert document is not None
    assert document.extracted_text == text
    assert document.content == original


def test_pdf_extraction_preserves_pages_and_reuses_saved_text(
    client: TestClient, admin_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    original = make_pdf(PDF_TEXT, b"", PDF_TEXT)
    document_id = upload(
        client, admin_headers, "guide.pdf", original, "application/pdf"
    )
    url = f"/documents/{document_id}/extract-text"
    extracted = client.post(url, headers=admin_headers)
    assert extracted.status_code == 200
    assert extracted.json()["text"].split("\f") == [
        "Reset the VPN connection.",
        "",
        "Reset the VPN connection.",
    ]

    def fail_on_extraction(*_args: object) -> str:
        pytest.fail("The API parsed the PDF again instead of reading the stored result")

    monkeypatch.setattr(documents, "extract_document_text", fail_on_extraction)
    retry = client.post(url, headers=admin_headers)
    assert retry.status_code == 200
    assert retry.json() == extracted.json()


@pytest.mark.parametrize(
    "content, detail",
    [
        (b"%PDF-1.7\ninvalid PDF body\n%%EOF\n", "Could not read PDF text"),
        (make_pdf(PDF_IMAGE), "PDF contains no extractable text"),
        (make_pdf(PDF_TEXT, encrypted=True), "Encrypted PDF files are not supported"),
    ],
    ids=["damaged", "image-only", "encrypted"],
)
def test_failed_pdf_extraction_preserves_original(
    client: TestClient,
    db: Session,
    admin_headers: dict[str, str],
    content: bytes,
    detail: str,
) -> None:
    document_id = upload(client, admin_headers, "guide.pdf", content, "application/pdf")
    response = client.post(
        f"/documents/{document_id}/extract-text", headers=admin_headers
    )
    assert response.status_code == 422
    assert response.json() == {"detail": detail}
    document = db.get(Document, document_id)
    assert document is not None
    assert document.extracted_text is None
    assert document.content == content


@pytest.mark.parametrize(
    "limit, value, contents",
    [
        ("MAX_PDF_PAGES", 2, (PDF_TEXT, b"", b"")),
        ("MAX_PDF_STREAM_BYTES", 256, (PDF_TEXT + b" " * 1024,)),
        ("MAX_PDF_TEXT_CHARS", 8, (PDF_TEXT,)),
    ],
)
def test_pdf_processing_limits(
    monkeypatch: pytest.MonkeyPatch, limit: str, value: int, contents: tuple[bytes, ...]
) -> None:
    original = make_pdf(*contents)
    monkeypatch.setattr(document_extraction, limit, value)
    with pytest.raises(
        document_extraction.DocumentExtractionError, match="exceeds processing limits"
    ):
        document_extraction.extract_document_text(original, "application/pdf")


def test_extraction_requires_admin(
    client: TestClient, admin_headers: dict[str, str], user_headers: dict[str, str]
) -> None:
    document_id = upload(client, admin_headers, "guide.txt", b"VPN", "text/plain")
    url = f"/documents/{document_id}/extract-text"
    assert client.post(url).status_code == 401
    assert client.post(url, headers=user_headers).status_code == 403
    assert (
        client.post("/documents/999/extract-text", headers=admin_headers).status_code
        == 404
    )
