"""Queue behaviour under load, against real Redis, with the LLM stubbed out.

The stub isolates what this eval is about (delivery semantics), so the numbers
say nothing about model latency. Checks:
  * duplicate webhook deliveries are processed zero times
  * per-user order is preserved under concurrency
  * bursts are debounced into fewer turns
  * transient failures are retried to success
  * a poison user is dead-lettered without blocking others

Run:  python -m eval.queue_eval
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from pathlib import Path

from wca import config
from wca.agent import TurnResult
from wca.bus import Bus, connect
from wca.worker import Worker

OUT = Path(__file__).parent / "results"
USERS, MSGS_PER_USER, DUP_RATE, FAIL_RATE = 200, 5, 0.2, 0.05


class StubAgent:
    def __init__(self) -> None:
        self.seen: dict[str, list[str]] = {}
        self.turns = 0
        self.failed_once: set[str] = set()
        self.rng = random.Random(3)

    async def handle(self, user_id: str, texts: list[str]) -> TurnResult:
        await asyncio.sleep(0.02)  # pretend work
        if user_id == "poison":
            raise RuntimeError("always fails")
        key = f"{user_id}:{texts[0]}"
        if key not in self.failed_once and self.rng.random() < FAIL_RATE:
            self.failed_once.add(key)
            raise RuntimeError("transient")
        self.seen.setdefault(user_id, []).extend(texts)
        self.turns += 1
        return TurnResult(reply="ok")


class StubChannel:
    async def send(self, user_id: str, text: str) -> None:
        pass


class StubRuntime:
    def __init__(self, bus: Bus, agent: StubAgent):
        self.bus, self.agent, self.channel = bus, agent, StubChannel()


async def main() -> None:
    redis = connect()
    await redis.flushdb()
    config.MAX_DELIVERIES = 3
    bus = Bus(redis, shards=4, debounce_ms=150)
    await bus.ensure_groups()
    agent = StubAgent()
    worker = Worker(
        StubRuntime(bus, agent), name="eval", reclaim_every_s=0.5, reclaim_idle_ms=300
    )
    run = asyncio.create_task(worker.run())

    rng = random.Random(1)
    sent, dups_sent, accepted_dups = 0, 0, 0
    t0 = time.perf_counter()

    async def user_session(u: str) -> None:
        nonlocal sent, dups_sent, accepted_dups
        for i in range(MSGS_PER_USER):
            await bus.enqueue_inbound(u, f"m{i}", f"{u}-SM{i}")
            sent += 1
            if rng.random() < DUP_RATE:  # provider retries the webhook
                dups_sent += 1
                accepted_dups += await bus.enqueue_inbound(u, f"m{i}", f"{u}-SM{i}")
            await asyncio.sleep(rng.uniform(0, 0.1))  # bursty typing

    users = [f"u{i}" for i in range(USERS)]
    await asyncio.gather(*(user_session(u) for u in users))
    await bus.enqueue_inbound("poison", "x", "poison-SM0")

    expected = [f"m{i}" for i in range(MSGS_PER_USER)]
    deadline = time.time() + 60
    while time.time() < deadline:
        done = sum(agent.seen.get(u) == expected for u in users)
        dlq = await redis.xlen("wca:dlq")
        if done == USERS and dlq >= 1:
            break
        await asyncio.sleep(0.2)
    elapsed = time.perf_counter() - t0
    worker.stop()
    await run

    order_ok = sum(agent.seen.get(u) == expected for u in users)
    processed = sum(len(v) for v in agent.seen.values())
    res = {
        "users": USERS,
        "messages_sent": sent,
        "duplicate_deliveries_sent": dups_sent,
        "duplicates_accepted": accepted_dups,
        "messages_processed": processed,
        "users_with_exact_order": order_ok,
        "turns_after_debounce": agent.turns,
        "transient_failures_injected": len(agent.failed_once),
        "dead_lettered": await redis.xlen("wca:dlq"),
        "elapsed_s": round(elapsed, 2),
        "throughput_msgs_per_s": round(processed / elapsed, 1),
    }
    print(json.dumps(res, indent=2))
    OUT.mkdir(exist_ok=True)
    (OUT / "queue.json").write_text(json.dumps(res, indent=2))
    if os.getenv("KEEP") != "1":
        await redis.flushdb()
    await redis.aclose()


if __name__ == "__main__":
    asyncio.run(main())
