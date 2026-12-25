"""One made-up person and a made-up week. Replace it when data/make_people.py exists."""

from datetime import date, datetime, time, timedelta

from pydantic_ai.models import Model

from .cards import load
from .service import Services
from .session import Agenda, Conversation, Patient, Slot

HOURS = (time(8, 40), time(13, 40), time(16, 20))
# National holidays with a fixed date, as (day, month). The movable and the local ones come with the real agenda
HOLIDAYS = {(1, 1), (21, 4), (1, 5), (7, 9), (12, 10), (2, 11), (15, 11), (20, 11), (25, 12)}


def maria() -> Conversation:
    return Conversation(Patient(id=7, first_name="Maria", birthday=(3, 5)))


def services(model: Model | None = None, first_day: date | None = None) -> Services:
    day = first_day or date.today() + timedelta(days=7)
    fortnight = [day + timedelta(days=n) for n in range(14)]
    days = [d for d in fortnight if d.weekday() < 5 and (d.day, d.month) not in HOLIDAYS][:5]
    times = [datetime.combine(d, h) for d in days for h in HOURS]
    return Services(Agenda([Slot(n, t) for n, t in enumerate(times, start=1)]), load(), model)
