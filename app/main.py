from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.dependencies import DbSession
from app.api.documents import router as documents_router
from app.api.tickets import router as tickets_router
from app.core.config import get_jwt_secret


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    get_jwt_secret()
    yield


app = FastAPI(
    title="AI Support Desk",
    description="AI-powered IT support platform",
    version="0.2.0",
    lifespan=lifespan,
)

app.include_router(auth_router)
app.include_router(tickets_router)
app.include_router(documents_router)
app.include_router(chat_router)

WEB_DIR = Path(__file__).with_name("web")
app.mount("/ui/assets", StaticFiles(directory=WEB_DIR / "assets"), name="ui_assets")


@app.get("/ui/", include_in_schema=False)
def web_interface() -> FileResponse:
    return FileResponse(
        WEB_DIR / "index.html",
        headers={
            "Cache-Control": "no-cache",
            "Content-Security-Policy": (
                "default-src 'none'; script-src 'self'; style-src 'self'; "
                "img-src 'self' data:; connect-src 'self'; base-uri 'none'; "
                "form-action 'self'; frame-ancestors 'none'"
            ),
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    _request: Request, error: RequestValidationError
) -> JSONResponse:
    # Validation errors can otherwise echo passwords or other request inputs.
    details = [
        {"loc": issue["loc"], "msg": issue["msg"], "type": issue["type"]}
        for issue in error.errors()
    ]
    return JSONResponse(
        {"detail": details}, status_code=status.HTTP_422_UNPROCESSABLE_CONTENT
    )


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Welcome to AI Support Desk",
        "version": "0.2.0",
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get(
    "/health/ready",
    description="Check that the API can execute a database query.",
    responses={503: {"description": "The database is unavailable"}},
)
def readiness_check(db: DbSession) -> dict[str, str]:
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "The database is unavailable"
        ) from None
    return {"status": "ready"}
