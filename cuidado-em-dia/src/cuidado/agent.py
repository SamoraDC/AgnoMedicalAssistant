"""The only place where a language model is called. It decides, and it never writes what the person reads."""

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel
from pydantic_ai import Agent, ModelRetry, RunContext

from .cards import Card
from .session import Agenda, Slot


class Answer(BaseModel):
    """Ela tem uma dúvida, um medo ou uma vergonha, e existe uma ficha que responde."""

    card_id: str


class OfferSlot(BaseModel):
    """Ela quer marcar ou trocar o horário. Veja antes os horários com find_slots."""

    slot_id: int


class AlreadyDone(BaseModel):
    """Ela diz que já fez o exame."""


class AskAgain(BaseModel):
    """Cumprimento, recusa do horário oferecido ou mensagem que você não entendeu."""


class CallStaff(BaseModel):
    """Sintoma, violência, sofrimento, caso de saúde particular, cancelamento, reclamação ou dúvida sem ficha."""

    reason: Literal["symptom", "violence", "distress", "exception", "other"]


class OptOut(BaseModel):
    """Ela pede para não receber mais mensagens."""


Decision = Answer | OfferSlot | AlreadyDone | AskAgain | CallStaff | OptOut


@dataclass
class Deps:
    cards: dict[str, Card]
    agenda: Agenda
    last_sent: str = ""
    shown: dict[int, Slot] = field(default_factory=dict)


agent = Agent(
    deps_type=Deps,
    output_type=[Answer, OfferSlot, AlreadyDone, AskAgain, CallStaff, OptOut],
    retries=2,
    instructions=(
        "Você lê a mensagem de uma pessoa com o exame preventivo atrasado e decide o próximo passo. "
        "Se ela falar de algo que sente no corpo ou da própria saúde, chame a equipe. Na incerteza, também."
    ),
)


@agent.instructions
def context(ctx: RunContext[Deps]) -> str:
    titles = "\n".join(f"- {c.id}: {c.title}" for c in ctx.deps.cards.values())
    return f"Fichas:\n{titles}\n\nÚltima mensagem que ela recebeu: {ctx.deps.last_sent}"


@agent.tool
def find_slots(ctx: RunContext[Deps], period: Literal["morning", "afternoon", "any"] = "any") -> list[str]:
    """Lista até três horários livres na unidade."""
    slots = ctx.deps.agenda.free(period)
    ctx.deps.shown |= {s.id: s for s in slots}
    return [f"{s.id}: {s}" for s in slots]


@agent.output_validator
def check_decision(ctx: RunContext[Deps], d: Decision) -> Decision:
    if isinstance(d, Answer) and d.card_id not in ctx.deps.cards:
        raise ModelRetry(f"Ficha inexistente. Use uma destas: {', '.join(ctx.deps.cards)}")
    if isinstance(d, OfferSlot) and d.slot_id not in ctx.deps.shown:
        raise ModelRetry("Só ofereça horário que veio de find_slots.")
    return d
