"""Same agent, two places to run it. At home there is no quota, on the public page there is."""

import os

from groq import AsyncGroq
from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.groq import GroqModel
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.providers.groq import GroqProvider
from pydantic_ai.providers.ollama import OllamaProvider

# The open models of OpenAI, the one that got more conversations right in evals/ first.
# The free plan gives each one 10 calls a minute and 100 a day, checked on 2026-12-24.
FREE_ON_GROQ = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")


def on_groq(name: str, max_retries: int = 0) -> Model:
    """One model on Groq. max_retries=0, so when its free quota is over it fails at once instead of waiting."""
    key = os.getenv("GROQ_API_KEY") or os.getenv("GROQ")
    return GroqModel(name, provider=GroqProvider(groq_client=AsyncGroq(api_key=key, max_retries=max_retries)))


def build(where: str | None = None, name: str = "gpt-oss:20b") -> Model:
    if (where or os.getenv("RUN_AT", "home")) == "home":
        return OllamaModel(name, provider=OllamaProvider(base_url="http://localhost:11434/v1"))
    return FallbackModel(*(on_groq(model) for model in FREE_ON_GROQ))  # the second one takes over from the first
