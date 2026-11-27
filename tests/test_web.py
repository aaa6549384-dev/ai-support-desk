from fastapi.testclient import TestClient


def test_web_interface_and_assets_are_served_by_fastapi(client: TestClient) -> None:
    page = client.get("/ui/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert "AI Support Desk" in page.text

    script = client.get("/ui/assets/app.js")
    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]
    assert (
        client.get("/ui/assets/styles.css")
        .headers["content-type"]
        .startswith("text/css")
    )
    assert client.get("/").json()["version"]
