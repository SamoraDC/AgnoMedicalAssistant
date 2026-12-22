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
from .model import build
from .service import TEXTS, handle

log = logging.getLogger("cuidado")
MAX_MESSAGES, MAX_CALLS_PER_DAY, MAX_OPEN = 15, 250, 300  # three free models give about 300 calls a day


class Started(BaseModel):
    id: str
    text: str


class Message(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class Reply(BaseModel):
    text: str | None
    stage: str
    replay: bool = False  # true when the free quota is over, so the page goes back to a recording


class QueueItem(BaseModel):
    conversation_id: str
    reasons: list[str]
    last_message: str
    identified: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.sv, app.state.open, app.state.calls = services(build()), {}, Counter()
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
def start(request: Request) -> Started:
    state, today = request.app.state, date.today()
    state.open = {k: v for k, v in state.open.items() if v[0] == today}  # yesterday's talks are gone
    while len(state.open) >= MAX_OPEN:
        state.open.pop(next(iter(state.open)))  # the oldest one makes room
    key, conv = uuid4().hex, maria()
    state.open[key] = (today, conv)
    return Started(id=key, text=TEXTS["hello"].format(name=conv.patient.first_name))


@app.post("/conversations/{key}/messages")
async def send(key: str, message: Message, request: Request) -> Reply:
    state, today = request.app.state, date.today()
    if key not in state.open:
        raise HTTPException(404)
    conv = state.open[key][1]
    async with conv.lock:
        sent = sum(who == "person" for who, _ in conv.transcript)
        if sent >= MAX_MESSAGES or state.calls[today] >= MAX_CALLS_PER_DAY:
            return Reply(text=None, stage=conv.stage, replay=True)
        before = conv.requests
        text = await handle(conv, message.text, state.sv)
        state.calls[today] += conv.requests - before
        return Reply(text=text, stage=conv.stage, replay=conv.outcome == "staff:assistant_failed")


@app.get("/queue")
def queue(request: Request, user: Annotated[str, Depends(staff)]) -> list[QueueItem]:
    log.info("%s opened the queue", user)
    return [
        QueueItem(conversation_id=k, reasons=t.reasons, last_message=t.last_message, identified=t.identified)
        for k, (_, conv) in request.app.state.open.items()
        if (t := conv.ticket)
    ]
