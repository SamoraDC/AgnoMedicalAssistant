"""The web application: the health check, the hosts it accepts and how it reports errors."""

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import get_settings
from src.core import OCRError


@pytest.fixture
def client(monkeypatch):
    """The application as the README runs it, with DEBUG=true."""
    monkeypatch.setenv("DEBUG", "true")
    get_settings.cache_clear()
    app = create_app()

    @app.get("/fails-with-reason")
    async def fails_with_reason():
        raise OCRError("No text content found", details={"file": "exam.pdf"})

    @app.get("/fails-without-warning")
    async def fails_without_warning():
        raise RuntimeError("password: secret")

    @app.get("/needs-a-number")
    async def needs_a_number(number: int):
        return number

    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_says_it_is_healthy(client):
    answer = client.get("/health")

    assert answer.status_code == 200
    assert answer.json() == {
        "status": "healthy",
        "app_name": "Triador",
        "version": "0.1.0",
        "environment": "development",
    }


def test_a_known_error_says_what_happened(client):
    answer = client.get("/fails-with-reason")

    assert answer.status_code == 400
    assert answer.json() == {
        "error": "OCRError",
        "message": "No text content found",
        "details": {"file": "exam.pdf"},
    }


def test_an_unknown_error_gives_nothing_away(client):
    answer = client.get("/fails-without-warning")

    assert answer.status_code == 500
    assert "secret" not in answer.text


def test_a_wrong_request_is_refused(client):
    assert client.get("/needs-a-number", params={"number": "many"}).status_code == 422


def test_outside_debug_only_the_configured_hosts_are_served():
    client = TestClient(create_app(), base_url="https://somewhere-else.com")

    assert client.get("/health").status_code == 400
    assert client.get("/health", headers={"host": "yourdomain.com"}).status_code == 200
