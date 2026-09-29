"""HTTP surface: Twilio WhatsApp webhook, a local simulator, and introspection.

Run:  uvicorn wca.api:app --port 8000        (set RUN_WORKER=1 to consume in-process)
"""

from __future__ import annotations

import asyncio
import os
import uuid
from contextlib import asynccontextmanager
from urllib.parse import parse_qsl

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field

from wca import config
from wca.channels import valid_twilio_request
from wca.runtime import Runtime
from wca.worker import Worker

MAX_TEXT = 2000


@asynccontextmanager
async def lifespan(app: FastAPI):
    rt = await Runtime.create()
    app.state.rt = rt
    worker_task = None
    if os.getenv("RUN_WORKER") == "1":
        await rt.matcher.load()
        worker = Worker(rt, name="api-worker")
        worker_task = asyncio.create_task(worker.run())
    yield
    if worker_task:
        worker.stop()
        await worker_task
    await rt.close()


app = FastAPI(title="WhatsApp Career Agent", lifespan=lifespan)


@app.post("/webhook/twilio")
async def twilio_webhook(request: Request) -> Response:
    params = dict(parse_qsl((await request.body()).decode()))
    url = config.PUBLIC_WEBHOOK_URL or str(request.url)
    if not valid_twilio_request(
        url, params, request.headers.get("X-Twilio-Signature", "")
    ):
        raise HTTPException(403, "bad signature")
    user, text, sid = (
        params.get("From", ""),
        params.get("Body", ""),
        params.get("MessageSid", ""),
    )
    if user and sid:
        await request.app.state.rt.bus.enqueue_inbound(user, text[:MAX_TEXT], sid)
    # Reply is sent asynchronously by the worker; ack Twilio immediately.
    return Response("<Response/>", media_type="application/xml")


class SimMessage(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    message_id: str | None = None


@app.post("/sim/messages")
async def sim_message(m: SimMessage, request: Request) -> dict:
    accepted = await request.app.state.rt.bus.enqueue_inbound(
        m.user_id, m.text, m.message_id or uuid.uuid4().hex
    )
    return {"accepted": accepted}


@app.get("/sim/outbox/{user_id}")
async def sim_outbox(user_id: str, request: Request) -> dict:
    return {"messages": await request.app.state.rt.bus.outbox_pop_all(user_id)}


@app.get("/users/{user_id}/memory")
async def user_memory(user_id: str, request: Request) -> dict:
    rt: Runtime = request.app.state.rt
    async with rt.pool.connection() as c:
        cur = await c.execute(
            "SELECT text, created_at FROM memories WHERE user_id = %s ORDER BY id",
            (user_id,),
        )
        memories = await cur.fetchall()
    return {
        "profile": await rt.memory.profile(user_id),
        "summary": await rt.bus.get_summary(user_id),
        "memories": memories,
    }


@app.get("/health")
async def health(request: Request) -> dict:
    rt: Runtime = request.app.state.rt
    await rt.redis.ping()
    async with rt.pool.connection() as c:
        await c.execute("SELECT 1")
    return {"status": "ok"}
