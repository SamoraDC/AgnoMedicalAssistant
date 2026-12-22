"""Talk to the assistant in the terminal. Maria was born on 3 May.

uv run python -m cuidado.terminal            the model runs at home, through Ollama
uv run python -m cuidado.terminal --simple   no model, one keyword plays its part
"""

import asyncio
import logging
import os
import re
import sys

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel

from .demo import maria, services
from .model import build
from .service import TEXTS, handle
from .session import Stage


def keyword(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Stands in for the model, to try the whole flow with no GPU and no key."""
    last = messages[-1].parts[-1]
    if isinstance(last, ToolReturnPart) and (first := re.search(r"\d+", str(last.content))):
        return ModelResponse(parts=[ToolCallPart("final_result_OfferSlot", {"slot_id": int(first[0])})])
    wants_a_slot = "marc" in str(getattr(last, "content", "")).lower()
    return ModelResponse(parts=[ToolCallPart("find_slots" if wants_a_slot else "final_result_AskAgain", {})])


async def talk(model: Model) -> None:
    conv, sv = maria(), services(model)
    print("assistente:", TEXTS["hello"].format(name=conv.patient.first_name))
    while conv.stage not in (Stage.CLOSED, Stage.WITH_STAFF):
        text = input("você: ").strip()
        if text:
            print("assistente:", await handle(conv, text, sv))
    print(f"[fim, {conv.outcome}]")


if __name__ == "__main__":
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    logging.basicConfig(level=logging.WARNING, format="[%(message)s]")
    try:
        asyncio.run(talk(FunctionModel(keyword) if "--simple" in sys.argv else build("home")))
    except (EOFError, KeyboardInterrupt):
        print()
