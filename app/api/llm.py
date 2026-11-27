import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Annotated

from fastapi import Depends, HTTPException, status

from app.ai.providers.base import LlmProvider, LlmProviderError
from app.ai.providers.factory import create_llm_provider
from app.core.config import get_llm_provider_name

logger = logging.getLogger("uvicorn.error.ai_support_desk")


def get_llm_provider() -> LlmProvider:
    try:
        return create_llm_provider(get_llm_provider_name())
    except ValueError as error:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(error)) from None


ConfiguredLlmProvider = Annotated[LlmProvider, Depends(get_llm_provider)]


@contextmanager
def observe_ai_operation(operation: str, provider: LlmProvider) -> Iterator[None]:
    started = perf_counter()
    outcome = "interrupted"
    retry_after = None
    try:
        yield
    except LlmProviderError as error:
        outcome = "unavailable"
        retry_after = error.retry_after
        headers = {"Retry-After": str(retry_after)} if retry_after is not None else None
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The answer provider is unavailable",
            headers=headers,
        ) from None
    else:
        outcome = "completed"
    finally:
        logger.info(
            json.dumps(
                {
                    "event": "ai_operation",
                    "operation": operation,
                    "provider": provider.name,
                    "outcome": outcome,
                    "duration_ms": round((perf_counter() - started) * 1000, 2),
                    "retry_after": retry_after,
                }
            )
        )
