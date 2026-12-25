"""One made-up person and a made-up week. Replace it when data/make_people.py exists."""

from datetime import date, datetime, time, timedelta

from pydantic_ai.models import Model

from .cards import load
from .service import Services
from .session import Agenda, Conversation, Patient, Slot

HOURS = (time(8, 40), time(13, 40), time(16, 20))


def maria() -> Conversation:
    return Conversation(Patient(id=7, first_name="Maria", birthday=(3, 5)))


def services(model: Model | None = None, first_day: date | None = None) -> Services:
    day = first_day or date.today() + timedelta(days=7)
    days = [day + timedelta(days=n) for n in range(7)]
    times = [datetime.combine(d, h) for d in days if d.weekday() < 5 for h in HOURS]
    return Services(Agenda([Slot(n, t) for n, t in enumerate(times, start=1)]), load(), model)
