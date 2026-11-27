import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def get_database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not configured")
    return url


def get_jwt_secret() -> str:
    secret = os.getenv("JWT_SECRET", "")
    if len(secret.encode("utf-8")) < 32:
        raise RuntimeError("JWT_SECRET must be at least 32 bytes long")
    return secret


def get_embedding_model_directory() -> Path:
    project_root = Path(__file__).resolve().parents[2]
    path = Path(
        os.getenv("EMBEDDING_MODEL_DIR") or ".models/multilingual-e5-small"
    ).expanduser()
    return project_root / path


def get_llm_provider_name() -> str:
    return os.getenv("LLM_PROVIDER", "fake").strip().lower()


def get_groq_api_key() -> str:
    return os.getenv("GROQ_API_KEY", "").strip()


def get_gemini_api_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip()
