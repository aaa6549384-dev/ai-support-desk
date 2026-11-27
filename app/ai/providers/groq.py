import httpx

from app.ai.providers.base import LlmProviderError
from app.ai.providers.transport import post_completion

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-20b"


def _completion_text(response: httpx.Response) -> str:
    try:
        choice = response.json()["choices"][0]
        content = choice["message"]["content"]
        if (
            choice["finish_reason"] == "stop"
            and isinstance(content, str)
            and content.strip()
        ):
            return content
    except (IndexError, KeyError, TypeError, ValueError):
        pass
    raise LlmProviderError("Groq returned an incomplete or invalid completion")


class GroqLlmProvider:
    name = "groq"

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
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "reasoning_effort": "low",
            "max_completion_tokens": 1024,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_response",
                    "strict": True,
                    "schema": response_schema,
                },
            },
        }
        response = await post_completion(
            GROQ_CHAT_URL,
            provider_name="Groq",
            headers={"Authorization": f"Bearer {self._api_key}"},
            payload=payload,
            transport=self._transport,
        )
        return _completion_text(response)
