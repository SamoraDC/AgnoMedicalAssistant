"""Official answers. One short card per question, each with its source, exceptions and review date."""

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel

FOLDER = Path(__file__).parents[2] / "cards"


class Card(BaseModel):
    id: str
    title: str
    answer: str
    not_for: list[str] = []
    source: str
    url: str
    checked_on: date
    reviewed_by: str | None = None  # the nurse who read it

    def __str__(self) -> str:
        """What the person reads. The exceptions always go along, and nobody has to say which one is theirs."""
        if not self.not_for:
            return self.answer
        who = " ou ".join(filter(None, [", ".join(self.not_for[:-1]), self.not_for[-1]]))
        return f"{self.answer} Isso não vale para {who}. Se for o seu caso, responda EQUIPE."


def load(folder: Path = FOLDER) -> dict[str, Card]:
    cards = [Card(**yaml.safe_load(p.read_text(encoding="utf-8"))) for p in sorted(folder.glob("*.yaml"))]
    return {card.id: card for card in cards}
