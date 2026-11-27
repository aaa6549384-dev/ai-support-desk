import json


class FakeLlmProvider:
    """Return deterministic outputs for local chat and ticket previews."""

    name = "fake"

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, object],
    ) -> str:
        payload = json.loads(user_prompt)
        if "description" in payload:
            return json.dumps(
                {
                    "title": "IT support request",
                    "category": "other",
                    "priority": "medium",
                }
            )
        source = payload["sources"][0]
        return json.dumps(
            {"answer": source["text"], "source_ids": [source["id"]]}, ensure_ascii=False
        )
