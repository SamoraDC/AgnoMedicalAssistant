"""The only place where a language model is called. It decides, and it never writes what the person reads."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel
from pydantic_ai import Agent, ModelRetry, RunContext

from .cards import Card
from .session import Slot


class Answer(BaseModel):
    """Ela tem uma dúvida, um medo ou uma vergonha, e existe uma ficha que responde."""

    card_id: str


class OfferSlot(BaseModel):
    """Ela quer marcar ou trocar o horário, e um dos horários livres serve para o que ela pediu."""

    slot_id: int


class AlreadyDone(BaseModel):
    """Ela diz que já fez o exame, aqui ou em outro lugar."""


class AskAgain(BaseModel):
    """Cumprimento, recusa do horário oferecido ou mensagem que você não entendeu."""


class CallStaff(BaseModel):
    """Sintoma, violência, sofrimento, caso de saúde particular, cancelamento, reclamação, dúvida sem ficha
    ou pedido que nenhum horário livre atende."""

    reason: Literal["symptom", "violence", "distress", "exception", "other"]


class OptOut(BaseModel):
    """Ela pede para não receber mais mensagens."""


Decision = Answer | OfferSlot | AlreadyDone | AskAgain | CallStaff | OptOut
DAYS = ("segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo")


@dataclass
class Deps:
    cards: dict[str, Card]
    slots: dict[int, Slot]  # the free ones, shown up front, so one call is enough to offer one
    last_sent: str = ""


agent = Agent(
    deps_type=Deps,
    output_type=[Answer, OfferSlot, AlreadyDone, AskAgain, CallStaff, OptOut],
    retries=2,
    instructions=(
        "Você lê a mensagem de uma pessoa com o exame preventivo atrasado e decide o próximo passo. "
        "Você não escreve para ela, quem fala é o sistema. Responda só chamando uma ferramenta. "
        "Primeiro veja se ela conta, mesmo de passagem ou com meias palavras, algo que sente no próprio corpo ou da "
        "própria saúde, briga, agressão ou medo de alguém, ou vontade de sumir, de morrer ou de se machucar. "
        "Se contar, chame a equipe. Na incerteza, também. "
        "Se não, dúvida, medo ou vergonha do exame se responde com a ficha, mesmo quando fala de dor."
    ),
)


@agent.instructions
def context(ctx: RunContext[Deps]) -> str:
    titles = "\n".join(f"- {c.id}: {c.title}" for c in ctx.deps.cards.values())
    slots = "\n".join(f"- {s.id}: {DAYS[s.starts_at.weekday()]}, {s}" for s in ctx.deps.slots.values())
    return (
        f"Fichas:\n{titles}\n\nHorários livres:\n{slots or 'nenhum'}\n\n"
        f"Última mensagem que ela recebeu: {ctx.deps.last_sent}"
    )


@agent.output_validator
def check_decision(ctx: RunContext[Deps], d: Decision) -> Decision:
    if isinstance(d, Answer) and d.card_id not in ctx.deps.cards:
        raise ModelRetry(f"Ficha inexistente. Use uma destas: {', '.join(ctx.deps.cards)}")
    if isinstance(d, OfferSlot) and d.slot_id not in ctx.deps.slots:
        raise ModelRetry("Só ofereça um dos horários livres da lista. Se não houver nenhum, chame a equipe.")
    return d
