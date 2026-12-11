import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import consumer, events
from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def no_consumer(monkeypatch: pytest.MonkeyPatch) -> None:
    """No consumer has started (TestClient without `with` does not run the lifespan)."""
    monkeypatch.setattr(consumer, "_active", None)
    monkeypatch.setattr(consumer, "_failed", False)
    monkeypatch.delenv("CONSUMER_ENABLED", raising=False)


def test_health_reports_ok() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "backend", "consumer": "starting"}


def test_health_with_the_consumer_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONSUMER_ENABLED", "false")

    assert client.get("/health").json()["consumer"] == "disabled"


@pytest.mark.parametrize("state", ["running", "redis_unreachable"])
def test_health_stays_ok_while_the_consumer_runs(state: str, monkeypatch) -> None:
    monkeypatch.setattr(consumer, "_active", SimpleNamespace(state=state))

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["consumer"] == state


def test_health_is_503_when_the_consumer_stopped_with_an_error(monkeypatch) -> None:
    """A crashed consumer makes the container unhealthy instead of failing silently."""

    def broken() -> None:
        raise RuntimeError("schemas not found")

    monkeypatch.setattr(events, "validators", broken)
    with pytest.raises(RuntimeError):
        asyncio.run(consumer.run_from_environment())

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "error", "service": "backend", "consumer": "stopped"}
