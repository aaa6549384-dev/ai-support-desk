from app.ai.providers.base import LlmProvider
from app.ai.providers.fake import FakeLlmProvider
from app.ai.providers.gemini import GeminiLlmProvider
from app.ai.providers.groq import GroqLlmProvider
from app.core.config import get_gemini_api_key, get_groq_api_key


def create_llm_provider(provider_name: str) -> LlmProvider:
    if provider_name == "fake":
        return FakeLlmProvider()
    if provider_name == "groq":
        api_key = get_groq_api_key()
        if not api_key:
            raise ValueError("GROQ_API_KEY is required to use Groq")
        return GroqLlmProvider(api_key)
    if provider_name == "gemini":
        api_key = get_gemini_api_key()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required to use Gemini")
        return GeminiLlmProvider(api_key)
    raise ValueError("LLM_PROVIDER must be set to fake, groq or gemini")
