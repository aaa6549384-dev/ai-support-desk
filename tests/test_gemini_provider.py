import asyncio
import json
from collections.abc import Callable

import httpx
import pytest

from app.ai.providers import gemini, transport
from app.ai.providers.base import LlmProviderError
from app.ai.rag import ANSWER_SCHEMA


def complete(handle: Callable[[httpx.Request], httpx.Response]) -> str:
    provider = gemini.GeminiLlmProvider(
        "test-key", transport=httpx.MockTransport(handle)
    )
    return asyncio.run(
        provider.generate(
            system_prompt="Use the supplied sources.",
            user_prompt='{"question":"VPN?"}',
            response_schema=ANSWER_SCHEMA,
        )
    )


def test_gemini_sends_json_schema_and_joins_visible_parts() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.host == "generativelanguage.googleapis.com"
        assert (
            request.url.path == "/v1beta/models/gemini-3.5-flash-lite:generateContent"
        )
        assert not request.url.params
        assert request.headers["x-goog-api-key"] == "test-key"
        assert json.loads(request.content) == {
            "systemInstruction": {"parts": [{"text": "Use the supplied sources."}]},
            "contents": [{"role": "user", "parts": [{"text": '{"question":"VPN?"}'}]}],
            "generationConfig": {
                "maxOutputTokens": 1024,
                "responseFormat": {
                    "text": {"mimeType": "APPLICATION_JSON", "schema": ANSWER_SCHEMA}
                },
            },
        }
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {"thought": True, "text": "Private reasoning"},
                                {"text": '{"answer":"Restart the VPN.",'},
                                {"text": '"source_ids":[1]}'},
                            ]
                        },
                    }
                ]
            },
        )

    assert complete(handle) == '{"answer":"Restart the VPN.","source_ids":[1]}'


@pytest.mark.parametrize(
    "reply",
    [
        {"promptFeedback": {"blockReason": "SAFETY"}},
        {"candidates": [{"finishReason": "MAX_TOKENS"}]},
        {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {"parts": [{"thought": True, "text": "Private"}]},
                }
            ]
        },
    ],
)
def test_gemini_rejects_incomplete_completions(reply: dict[str, object]) -> None:
    with pytest.raises(LlmProviderError, match="incomplete or invalid completion"):
        complete(lambda _: httpx.Response(200, json=reply))


def test_gemini_keeps_retry_hints_within_the_request_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delays: list[float] = []
    attempts = 0

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    def handle(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            429,
            headers={"Retry-After": "1"},
            json={
                "error": {
                    "message": "Private quota metadata",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.RetryInfo",
                            "retryDelay": "1.25s" if attempts == 1 else "12.25s",
                        }
                    ],
                }
            },
        )

    monkeypatch.setattr(transport, "sleep", record_sleep)
    with pytest.raises(LlmProviderError, match="temporarily unavailable") as error:
        complete(handle)
    assert attempts == 2
    assert delays == [2]
    assert error.value.retry_after == 13
    assert "Private quota metadata" not in str(error.value)
