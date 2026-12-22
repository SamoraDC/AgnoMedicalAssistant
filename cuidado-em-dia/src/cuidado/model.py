"""Same agent, two places to run it. At home there is no quota, on the public page there is."""

import os

from groq import AsyncGroq
from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.groq import GroqModel
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.providers.groq import GroqProvider
from pydantic_ai.providers.ollama import OllamaProvider

FREE_ON_GROQ = ("openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b")


def build(where: str | None = None, name: str = "gpt-oss:20b") -> Model:
    if (where or os.getenv("RUN_AT", "home")) == "home":
        return OllamaModel(name, provider=OllamaProvider(base_url="http://localhost:11434/v1"))
    # max_retries=0, so when one free quota is over it moves on at once instead of waiting
    provider = GroqProvider(groq_client=AsyncGroq(max_retries=0))
    return FallbackModel(*(GroqModel(m, provider=provider) for m in FREE_ON_GROQ))
