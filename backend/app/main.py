import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator

from fastapi import FastAPI, Response

from app import consumer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Run the event consumer (S4PT-62) in the background while the API runs."""
    task = asyncio.create_task(consumer.run_from_environment()) if consumer.enabled() else None
    yield
    if task is not None:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


app = FastAPI(title="ATLAS Backend", lifespan=lifespan)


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
