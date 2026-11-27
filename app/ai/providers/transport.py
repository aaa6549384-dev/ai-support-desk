from asyncio import sleep, timeout
from collections.abc import Callable

import httpx

from app.ai.providers.base import LlmProviderError

MAX_ATTEMPTS = 3
TOTAL_TIMEOUT = 30.0
MAX_RETRY_WAIT = 3
TRANSIENT_STATUSES = {429, 500, 502, 503, 504}


def _retry_after_seconds(response: httpx.Response) -> int | None:
    try:
        seconds = int(response.headers["Retry-After"])
    except (KeyError, ValueError):
        return None
    return max(0, seconds)


async def post_completion(
    url: str,
    *,
    provider_name: str,
    headers: dict[str, str],
    payload: dict[str, object],
    transport: httpx.AsyncBaseTransport | None = None,
    retry_hint: Callable[[httpx.Response], int | None] | None = None,
) -> httpx.Response:
    try:
        async with (
            timeout(TOTAL_TIMEOUT),
            httpx.AsyncClient(
                headers=headers,
                timeout=httpx.Timeout(10.0, connect=5.0),
                transport=transport,
            ) as client,
        ):
            for attempt in range(MAX_ATTEMPTS):
                retry_after = None
                try:
                    response = await client.post(url, json=payload)
                except httpx.TransportError:
                    # A timeout or connection failure can be transient.
                    pass
                else:
                    if response.is_success:
                        return response
                    if response.status_code not in TRANSIENT_STATUSES:
                        raise LlmProviderError(
                            f"{provider_name} rejected the completion request"
                        )
                    retry_after = _retry_after_seconds(response)
                    if retry_hint is not None:
                        hint = retry_hint(response)
                        if hint is not None:
                            retry_after = max(retry_after or 0, hint)

                if attempt == MAX_ATTEMPTS - 1 or (retry_after or 0) > MAX_RETRY_WAIT:
                    raise LlmProviderError(
                        f"{provider_name} is temporarily unavailable",
                        retry_after=retry_after,
                    )
                await sleep(max(0.5 * 2**attempt, retry_after or 0))
    except TimeoutError:
        raise LlmProviderError(
            f"{provider_name} exceeded the completion deadline"
        ) from None

    raise AssertionError("At least one completion attempt is required")
