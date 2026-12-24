"""HTTP layer. Thin on purpose, every rule lives in service.py."""

import logging
import os
from collections import Counter
from contextlib import asynccontextmanager
from datetime import date
from secrets import compare_digest
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, StringConstraints

from .demo import maria, services
from .gate import check
from .model import FREE_ON_GROQ, build
from .service import TEXTS, handle

log = logging.getLogger("cuidado")
MAX_MESSAGES, MAX_OPEN = 15, 300
MAX_LENGTH = 4000  # as much as people can send on a phone, because the gate has to read all of it
MAX_CALLS_PER_DAY = 80 * len(FREE_ON_GROQ)  # the free plan gives 100 a day to each model, this leaves some room


class Started(BaseModel):
    id: str
    text: str


class Message(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_LENGTH)]


class Reply(BaseModel):
    text: str | None
    stage: str
    replay: bool = False  # true when the free quota is over, so the page goes back to a recording


class QueueItem(BaseModel):
    conversation_id: str
    reasons: list[str]
    messages: list[str]
    identified: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.sv, app.state.day = services(build()), date.today()
    app.state.open, app.state.calls = {}, Counter()
    yield


app = FastAPI(title="Cuidado em Dia", lifespan=lifespan)


def staff(given: Annotated[HTTPBasicCredentials, Depends(HTTPBasic())]) -> str:
    password = os.getenv("STAFF_PASSWORD", "")
    if not password or not compare_digest(given.password.encode(), password.encode()):
        raise HTTPException(401, headers={"WWW-Authenticate": "Basic"})
    return given.username


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/conversations")
async def start(request: Request) -> Started:
    state, today = request.app.state, date.today()
    if state.day != today:  # yesterday's talks are gone, but not the ones the unit still has to answer
        state.open = {key: conv for key, conv in state.open.items() if conv.ticket}
        state.day, state.sv = today, services(state.sv.model)  # and the week on offer moves along
    while len(state.open) >= MAX_OPEN:  # the oldest one makes room, and the ones waiting for the unit go last
        state.open.pop(next((key for key, conv in state.open.items() if not conv.ticket), next(iter(state.open))))
    key, conv = uuid4().hex, maria()
    state.open[key] = conv
    return Started(id=key, text=TEXTS["hello"].format(name=conv.patient.first_name))


@app.post("/conversations/{key}/messages")
async def send(key: str, message: Message, request: Request) -> Reply:
    state, today = request.app.state, date.today()
    if key not in state.open:
        raise HTTPException(404)
    conv = state.open[key]
    async with conv.lock:
        sent = sum(who == "person" for who, _ in conv.transcript)
        spent = sent >= MAX_MESSAGES or state.calls[today] >= MAX_CALLS_PER_DAY
        if spent and check(message.text) is None:  # the gate costs nothing, so no budget silences it
            return Reply(text=None, stage=conv.stage, replay=True)
        before = conv.requests
        text = await handle(conv, message.text, state.sv)
        state.calls[today] += conv.requests - before
        return Reply(text=text, stage=conv.stage, replay=conv.outcome == "staff:assistant_failed")


@app.get("/queue")
async def queue(request: Request, user: Annotated[str, Depends(staff)]) -> list[QueueItem]:
    log.info("%s opened the queue", user)
    return [
        QueueItem(conversation_id=k, reasons=t.reasons, messages=t.messages, identified=t.identified)
        for k, conv in request.app.state.open.items()
        if (t := conv.ticket)
    ]
