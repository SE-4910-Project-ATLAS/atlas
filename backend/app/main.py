import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator

from fastapi import FastAPI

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
def health() -> dict[str, str]:
    """Liveness check used by Docker Compose."""
    return {"status": "ok", "service": "backend"}
