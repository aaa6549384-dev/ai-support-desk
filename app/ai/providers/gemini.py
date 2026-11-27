import re

import httpx

from app.ai.providers.base import LlmProviderError
from app.ai.providers.transport import post_completion

GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_CHAT_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
RETRY_INFO = "type.googleapis.com/google.rpc.RetryInfo"
RETRY_DURATION = re.compile(r"([0-9]{1,12})(?:\.([0-9]{1,9}))?s")


def _retry_hint(response: httpx.Response) -> int | None:
    try:
        details = response.json()["error"]["details"]
    except (KeyError, TypeError, ValueError):
        return None
    if not isinstance(details, list):
        return None
    for detail in details:
        if not isinstance(detail, dict) or detail.get("@type") != RETRY_INFO:
            continue
        delay = detail.get("retryDelay")
        if isinstance(delay, str) and (match := RETRY_DURATION.fullmatch(delay)):
            seconds, fraction = match.groups()
            return int(seconds) + bool(fraction and fraction.strip("0"))
    return None


def _completion_text(response: httpx.Response) -> str:
    try:
        candidate = response.json()["candidates"][0]
        if candidate["finishReason"] == "STOP":
            parts = candidate["content"]["parts"]
            content = "".join(
                part["text"]
                for part in parts
                if isinstance(part, dict)
                and not part.get("thought")
                and isinstance(part.get("text"), str)
            )
            if content.strip():
                return content
    except (IndexError, KeyError, TypeError, ValueError):
        pass
    raise LlmProviderError("Gemini returned an incomplete or invalid completion")


class GeminiLlmProvider:
    name = "gemini"

    def __init__(
        self, api_key: str, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._api_key = api_key
        self._transport = transport

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, object],
    ) -> str:
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "maxOutputTokens": 1024,
                "responseFormat": {
                    "text": {"mimeType": "APPLICATION_JSON", "schema": response_schema}
                },
            },
        }
        response = await post_completion(
            GEMINI_CHAT_URL,
            provider_name="Gemini",
            headers={"x-goog-api-key": self._api_key},
            payload=payload,
            transport=self._transport,
            retry_hint=_retry_hint,
        )
        return _completion_text(response)
