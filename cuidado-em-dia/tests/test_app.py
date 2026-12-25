from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import FunctionModel

from cuidado import app as web
from cuidado import demo
from cuidado.model import FREE_ON_GROQ, build


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("RUN_AT", "home")
    monkeypatch.setenv("STAFF_PASSWORD", "only-for-this-test")
    with TestClient(web.app) as client:
        yield client


def test_a_talk_ends_up_in_the_queue(client):
    key = client.post("/conversations").json()["id"]
    for text in ("sim", "3 de maio"):
        client.post(f"/conversations/{key}/messages", json={"text": text})
    reply = client.post(f"/conversations/{key}/messages", json={"text": "to sangrando"}).json()
    assert reply["stage"] == "with_staff" and "192" in reply["text"]
    queue = client.get("/queue", auth=("ana", "only-for-this-test")).json()
    assert queue == [{"conversation_id": key, "reasons": ["symptom"], "messages": ["to sangrando"], "identified": True}]


def test_opening_many_talks_does_not_empty_the_queue(client, monkeypatch):
    monkeypatch.setattr(web, "MAX_OPEN", 3)
    waiting = client.post("/conversations").json()["id"]
    client.post(f"/conversations/{waiting}/messages", json={"text": "ele me bate"})
    others = [client.post("/conversations").json()["id"] for _ in range(5)]
    assert list(web.app.state.open) == [waiting, *others[-2:]]


def test_a_long_story_is_heard_and_read_by_a_person(client):
    keys = [client.post("/conversations").json()["id"] for _ in range(2)]
    story = "deixa eu te contar desde o começo. " * 40
    for text in ("sim", "3 de maio"):
        client.post(f"/conversations/{keys[1]}/messages", json={"text": text})
    ends = [(story + "ele me bate", "190"), (story, "equipe")]  # the second one has nothing the gate can hear
    for key, (text, said) in zip(keys, ends, strict=True):
        reply = client.post(f"/conversations/{key}/messages", json={"text": text}).json()
        assert reply["stage"] == "with_staff" and said in reply["text"]
    assert client.post(f"/conversations/{keys[0]}/messages", json={"text": "a" * 4001}).status_code == 422


def test_the_queue_is_closed_without_the_password(client, monkeypatch):
    assert client.get("/queue").status_code == 401
    assert client.get("/queue", auth=("ana", "guess")).status_code == 401
    monkeypatch.delenv("STAFF_PASSWORD")
    assert client.get("/queue", auth=("ana", "")).status_code == 401


def test_the_page_falls_back_to_a_recording_when_the_day_is_spent(client, monkeypatch):
    monkeypatch.setattr(web, "MAX_CALLS_PER_DAY", 0)
    key = client.post("/conversations").json()["id"]
    assert client.post(f"/conversations/{key}/messages", json={"text": "oi"}).json()["replay"] is True


def test_danger_is_heard_even_when_the_day_is_spent(client, monkeypatch):
    monkeypatch.setattr(web, "MAX_CALLS_PER_DAY", 0)  # the gate costs nothing, so no budget can silence it
    key = client.post("/conversations").json()["id"]
    reply = client.post(f"/conversations/{key}/messages", json={"text": "to sangrando muito"}).json()
    assert "192" in reply["text"] and reply["replay"] is False
    assert client.get("/queue", auth=("ana", "only-for-this-test")).json()[0]["reasons"] == ["symptom"]


def test_a_new_day_moves_the_slots_along(client, monkeypatch):
    class NextMonth(date):
        @classmethod
        def today(cls):
            return date.today() + timedelta(days=30)

    old = client.post("/conversations").json()["id"]
    for module in (web, demo):
        monkeypatch.setattr(module, "date", NextMonth)
    new = client.post("/conversations").json()["id"]
    assert all(slot.starts_at.date() > NextMonth.today() for slot in web.app.state.sv.agenda.free().values())
    codes = [client.post(f"/conversations/{key}/messages", json={"text": "sim"}).status_code for key in (old, new)]
    assert codes == [404, 200]  # yesterday's talks are gone


def test_the_page_runs_on_the_models_of_openai(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "not-a-key")
    chain = build("page")
    assert isinstance(chain, FallbackModel)
    assert [model.model_name for model in chain.models] == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    assert web.MAX_CALLS_PER_DAY < 100 * len(FREE_ON_GROQ)  # what the free plan gives in a day


def test_the_page_falls_back_to_a_recording_when_the_provider_says_no(client):
    def no_quota(messages, info):
        raise ModelHTTPError(429, "any model")

    web.app.state.sv.model = FunctionModel(no_quota)
    key = client.post("/conversations").json()["id"]
    texts = ("sim", "3 de maio", "esse exame dói?")
    replies = [client.post(f"/conversations/{key}/messages", json={"text": text}).json() for text in texts]
    assert [reply["replay"] for reply in replies] == [False, False, True]
