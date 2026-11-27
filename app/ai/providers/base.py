from typing import Protocol


class LlmProviderError(Exception):
    """The provider could not generate a response."""

    def __init__(self, message: str, *, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class LlmProvider(Protocol):
    @property
    def name(self) -> str: ...

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, object],
    ) -> str: ...
