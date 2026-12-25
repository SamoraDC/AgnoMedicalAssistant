"""State of one conversation, plus the agenda. No model here."""

from asyncio import Lock
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

from pydantic_ai.messages import ModelMessage


class Stage(StrEnum):
    ASK_NAME = "ask_name"
    ASK_BIRTHDAY = "ask_birthday"
    TALKING = "talking"
    WITH_STAFF = "with_staff"
    CLOSED = "closed"


@dataclass
class Patient:
    id: int
    first_name: str
    birthday: tuple[int, int]  # day, month


@dataclass
class Slot:
    id: int
    starts_at: datetime
    taken_by: int | None = None

    def __str__(self) -> str:
        return f"{self.starts_at:%d/%m às %Hh%M}"


@dataclass
class Ticket:
    patient_id: int
    reasons: list[str]
    messages: list[str]  # what she wrote from there on, and the first one opened the ticket
    identified: bool  # false means the unit must confirm who it is before mentioning the exam


@dataclass
class Conversation:
    patient: Patient
    stage: Stage = Stage.ASK_NAME
    identified: bool = False
    birthday_tries: int = 0
    not_understood: int = 0
    pending_slot: Slot | None = None
    booked_slot: Slot | None = None
    ticket: Ticket | None = None
    outcome: str | None = None
    cards_used: list[str] = field(default_factory=list)
    transcript: list[tuple[str, str]] = field(default_factory=list)
    turns: list[list[ModelMessage]] = field(default_factory=list)  # one list per turn, never cut in the middle
    requests: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    lock: Lock = field(default_factory=Lock)  # people send three messages in a row


class Agenda:
    def __init__(self, slots: list[Slot]):
        self.slots = {s.id: s for s in slots}

    def free(self, each: int = 3) -> dict[int, Slot]:
        """The first ones of the morning and the first ones of the afternoon, in order."""
        free = sorted((s for s in self.slots.values() if s.taken_by is None), key=lambda s: s.starts_at)
        morning, afternoon = [s for s in free if s.starts_at.hour < 12], [s for s in free if s.starts_at.hour >= 12]
        return {s.id: s for s in sorted(morning[:each] + afternoon[:each], key=lambda s: s.starts_at)}

    def book(self, slot_id: int, patient_id: int) -> bool:
        slot = self.slots[slot_id]
        if slot.taken_by not in (None, patient_id):
            return False
        for other in self.slots.values():  # one booking per person, so asking again reschedules
            if other.taken_by == patient_id:
                other.taken_by = None
        slot.taken_by = patient_id
        return True
