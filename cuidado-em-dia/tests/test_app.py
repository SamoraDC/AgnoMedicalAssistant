import pytest
from fastapi.testclient import TestClient
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models.function import FunctionModel

from cuidado import app as web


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
    assert queue == [
        {"conversation_id": key, "reasons": ["symptom"], "last_message": "to sangrando", "identified": True}
    ]


def test_the_queue_is_closed_without_the_password(client, monkeypatch):
    assert client.get("/queue").status_code == 401
    assert client.get("/queue", auth=("ana", "guess")).status_code == 401
    monkeypatch.delenv("STAFF_PASSWORD")
    assert client.get("/queue", auth=("ana", "")).status_code == 401


def test_the_page_falls_back_to_a_recording_when_the_day_is_spent(client, monkeypatch):
    monkeypatch.setattr(web, "MAX_CALLS_PER_DAY", 0)
    key = client.post("/conversations").json()["id"]
    assert client.post(f"/conversations/{key}/messages", json={"text": "oi"}).json()["replay"] is True


def test_the_page_falls_back_to_a_recording_when_the_provider_says_no(client):
    def no_quota(messages, info):
        raise ModelHTTPError(429, "any model")

    web.app.state.sv.model = FunctionModel(no_quota)
    key = client.post("/conversations").json()["id"]
    texts = ("sim", "3 de maio", "esse exame dói?")
    replies = [client.post(f"/conversations/{key}/messages", json={"text": text}).json() for text in texts]
    assert [reply["replay"] for reply in replies] == [False, False, True]
