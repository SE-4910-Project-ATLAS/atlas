import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator

from fastapi import FastAPI, Response

from app import alerts, auth, consumer, dashboard_api, driver_api

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Run the event consumer (S4PT-62) and the all-clear check (S4PT-75) in the background
    while the API runs."""
    auth.secret()  # S4PT-66: stop at start if JWT_SECRET is too short; warn if it is empty
    tasks = []
    if consumer.enabled():
        tasks.append(asyncio.create_task(consumer.run_from_environment()))
        tasks.append(asyncio.create_task(alerts.run_clearer_from_environment()))
    yield
    for task in tasks:
        task.cancel()
    for task in tasks:
        with contextlib.suppress(asyncio.CancelledError):
            await task


app = FastAPI(title="ATLAS Backend", lifespan=lifespan)
app.include_router(dashboard_api.router)  # login, cameras, /ws/operator (S4PT-66)
app.include_router(driver_api.router)  # registration, /ws/driver, POST /location (S4PT-65)


@app.get("/health")
def health(response: Response) -> dict[str, str]:
    """Liveness check used by Docker Compose.

    Also reports the event consumer (S4PT-62). If it stopped with an unexpected error the
    answer is 503, so Docker marks the container as unhealthy. "redis_unreachable" stays
    200, because the consumer reconnects on its own.
    """
    consumer_state = consumer.state()
    if consumer_state == "stopped":
        response.status_code = 503
        return {"status": "error", "service": "backend", "consumer": consumer_state}
    return {"status": "ok", "service": "backend", "consumer": consumer_state}
