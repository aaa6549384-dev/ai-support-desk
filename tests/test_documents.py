from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, inspect, select
from sqlalchemy.orm import Session

from app.ai.embedding_assets import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL_ID
from app.models.document import Document
from app.models.document_chunk import DocumentChunk

MAX_FILE_BYTES = 5 * 1024 * 1024
PDF_SAMPLE = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


@pytest.mark.parametrize(
    "filename, content, declared_type, expected_type",
    [
        ("guide.PDF", PDF_SAMPLE, "application/pdf", "application/pdf"),
        ("инструкция.txt", "Подключение к VPN\n".encode(), "text/plain", "text/plain"),
        (
            "guide.md",
            b"\xef\xbb\xbf# VPN\n",
            "application/octet-stream",
            "text/markdown",
        ),
        ("guide.markdown", b"# VPN\n", "text/plain; charset=UTF-8", "text/markdown"),
    ],
)
def test_upload_document(
    client: TestClient,
    db: Session,
    admin_headers: dict[str, str],
    filename: str,
    content: bytes,
    declared_type: str,
    expected_type: str,
) -> None:
    uploader_id = client.get("/auth/me", headers=admin_headers).json()["id"]
    response = client.post(
        "/documents/",
        files={"file": (filename, content, declared_type)},
        headers=admin_headers,
    )
    assert response.status_code == 201
    body = response.json()
    assert body == {
        "id": body["id"],
        "filename": filename,
        "media_type": expected_type,
        "size_bytes": len(content),
        "uploaded_by_id": uploader_id,
        "created_at": body["created_at"],
        "is_published": False,
    }
    assert body["created_at"]
    document = db.get(Document, body["id"])
    assert document is not None
    assert "content" in inspect(document).unloaded
    assert document.content == content


def test_only_admin_can_publish_or_unpublish_document(
    client: TestClient,
    db: Session,
    admin_headers: dict[str, str],
    user_headers: dict[str, str],
) -> None:
    upload = client.post(
        "/documents/",
        files={"file": ("guide.txt", b"VPN", "text/plain")},
        headers=admin_headers,
    )
    assert upload.status_code == 201
    document_id = upload.json()["id"]
    url = f"/documents/{document_id}/visibility"
    publish = {"is_published": True}
    assert client.patch(url, json=publish).status_code == 401
    assert client.patch(url, json=publish, headers=user_headers).status_code == 403
    assert (
        client.patch(
            "/documents/999/visibility", json=publish, headers=admin_headers
        ).status_code
        == 404
    )
    assert (
        client.patch(
            url, json={"is_published": "false"}, headers=admin_headers
        ).status_code
        == 422
    )

    for is_published in (True, True, False):
        response = client.patch(
            url, json={"is_published": is_published}, headers=admin_headers
        )
        assert response.status_code == 200
        assert response.json() == {**upload.json(), "is_published": is_published}
    document = db.get(Document, document_id)
    assert document is not None and document.is_published is False
    assert document.content == b"VPN"


def test_document_inventory_exposes_only_metadata_and_index_progress(
    client: TestClient,
    db: Session,
    admin_headers: dict[str, str],
    user_headers: dict[str, str],
) -> None:
    assert client.get("/documents/").status_code == 401
    assert client.get("/documents/", headers=user_headers).status_code == 403
    first = client.post(
        "/documents/",
        files={"file": ("guide.txt", b"VPN", "text/plain")},
        headers=admin_headers,
    ).json()
    second = client.post(
        "/documents/",
        files={"file": ("draft.txt", b"Notes", "text/plain")},
        headers=admin_headers,
    ).json()
    vector = [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)
    db.add_all(
        DocumentChunk(
            document_id=first["id"],
            chunk_index=index,
            text=f"Fragment {index}",
            embedding=vector if model is not None else None,
            embedding_model=model,
        )
        for index, model in enumerate((EMBEDDING_MODEL_ID, "old-model", None))
    )
    db.commit()

    inventory = client.get("/documents/", headers=admin_headers)
    assert inventory.status_code == 200
    assert inventory.headers["cache-control"] == "no-store"
    assert inventory.json() == [
        {**second, "chunk_count": 0, "indexed_chunks": 0},
        {**first, "chunk_count": 3, "indexed_chunks": 1},
    ]


def test_only_admins_can_upload_and_auth_runs_before_reading_body(
    client: TestClient, db: Session, user_headers: dict[str, str]
) -> None:
    reads = 0

    def malformed_upload() -> Iterator[bytes]:
        nonlocal reads
        reads += 1
        yield b"not multipart data"

    multipart_headers = {"Content-Type": "multipart/form-data; boundary=test"}
    anonymous = client.post(
        "/documents/", content=malformed_upload(), headers=multipart_headers
    )
    forbidden = client.post(
        "/documents/",
        content=malformed_upload(),
        headers={**multipart_headers, **user_headers},
    )
    assert anonymous.status_code == 401
    assert forbidden.status_code == 403
    assert reads == 0
    assert db.scalar(select(func.count(Document.id))) == 0


@pytest.mark.parametrize(
    "filename, content, declared_type, expected_status",
    [
        ("image.png", b"\x89PNG", "image/png", 415),
        ("guide.pdf", b"Just text", "application/pdf", 415),
        ("guide.pdf", PDF_SAMPLE, "text/plain", 415),
        ("guide.pdf", b"%PDF-1.7\n", "application/pdf", 415),
        ("guide.md", b"\xff", "text/markdown", 415),
        ("guide.txt", b"valid UTF-8\x00", "text/plain", 415),
        ("guide.txt", PDF_SAMPLE, "text/plain", 415),
        ("guide.md", b"\xef\xbb\xbf\r\n ", "text/markdown", 422),
        ("guide.txt", b"", "text/plain", 422),
        ("../guide.txt", b"text", "text/plain", 422),
    ],
)
def test_invalid_document_does_not_persist(
    client: TestClient,
    db: Session,
    admin_headers: dict[str, str],
    filename: str,
    content: bytes,
    declared_type: str,
    expected_status: int,
) -> None:
    response = client.post(
        "/documents/",
        files={"file": (filename, content, declared_type)},
        headers=admin_headers,
    )
    assert response.status_code == expected_status
    assert db.scalar(select(func.count(Document.id))) == 0


def test_only_one_file_field_is_accepted(
    client: TestClient, admin_headers: dict[str, str]
) -> None:
    file = ("guide.txt", b"text", "text/plain")
    assert (
        client.post(
            "/documents/", files={"wrong": file}, headers=admin_headers
        ).status_code
        == 422
    )
    repeated = client.post(
        "/documents/", files=[("file", file), ("file", file)], headers=admin_headers
    )
    assert repeated.status_code == 400
    assert client.post("/documents/", json={}, headers=admin_headers).status_code == 415


def test_upload_size_limits(
    client: TestClient, db: Session, admin_headers: dict[str, str]
) -> None:
    file_at_limit = b"a" * MAX_FILE_BYTES
    oversized_file = client.post(
        "/documents/",
        files={"file": ("guide.txt", file_at_limit + b"x", "text/plain")},
        headers=admin_headers,
    )
    assert oversized_file.status_code == 413
    assert oversized_file.json()["detail"] == "File exceeds 5 MiB"
    oversized_request = client.post(
        "/documents/",
        files={"file": ("guide.txt", file_at_limit + b"x" * (64 * 1024), "text/plain")},
        headers=admin_headers,
    )
    assert oversized_request.status_code == 413
    assert oversized_request.json()["detail"] == "Multipart request is too large"
    assert db.scalar(select(func.count(Document.id))) == 0

    # End the SQLite read transaction before the next request writes a row.
    db.rollback()
    accepted = client.post(
        "/documents/",
        files={"file": ("guide.txt", file_at_limit, "text/plain")},
        headers=admin_headers,
    )
    assert accepted.status_code == 201
    assert accepted.json()["size_bytes"] == MAX_FILE_BYTES


def test_swagger_lists_the_binary_file_field(client: TestClient) -> None:
    operation = client.get("/openapi.json").json()["paths"]["/documents/"]["post"]
    schema = operation["requestBody"]["content"]["multipart/form-data"]["schema"]
    assert schema["required"] == ["file"]
    assert schema["properties"]["file"] == {"type": "string", "format": "binary"}
    assert operation["security"] == [{"OAuth2PasswordBearer": []}]
