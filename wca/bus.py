"""Redis: inbound queue, idempotency, debounce, short-term context, outbox.

Inbound flow
------------
webhook -> `enqueue_inbound`:
  * SET NX on the provider message ID drops duplicate webhook deliveries.
  * The text is appended to a per-user buffer and the user's "due" time is
    pushed forward by DEBOUNCE_MS, so a burst ("hi" / "looking for jobs" /
    "in Pune") becomes one turn.
  * A stream entry is added to the user's shard only if one is not already
    pending for that user (SET NX on a scheduled flag).

worker -> `claim_batch`:
  * Waits until the user's due time has passed, then atomically drains the
    buffer and clears the flag. Messages arriving after the drain schedule a
    new entry, so nothing is lost and order is preserved.
  * Entries are XACKed only after the turn succeeds. Unacked entries are
    reclaimed with XAUTOCLAIM; after MAX_DELIVERIES they go to a dead-letter
    stream.
"""

from __future__ import annotations

import json
import time
import zlib
from typing import Any

from redis.asyncio import BlockingConnectionPool, Redis

from wca import config

GROUP = "workers"
DLQ = "wca:dlq"


def shard_for(user_id: str, shards: int | None = None) -> int:
    return zlib.crc32(user_id.encode()) % (shards or config.QUEUE_SHARDS)


def stream_key(shard: int) -> str:
    return f"wca:inbound:{shard}"


def connect(url: str | None = None, max_connections: int = 64) -> Redis:
    """Blocking pool: under a burst, callers wait for a free connection instead
    of failing with MaxConnectionsError (found by eval/queue_eval.py)."""
    pool = BlockingConnectionPool.from_url(
        url or config.REDIS_URL,
        max_connections=max_connections,
        timeout=20,
        decode_responses=True,
    )
    return Redis(connection_pool=pool)


def _now_ms() -> int:
    return int(time.time() * 1000)


class Bus:
    def __init__(
        self, redis: Redis, shards: int | None = None, debounce_ms: int | None = None
    ):
        self.r = redis
        self.shards = shards or config.QUEUE_SHARDS
        self.debounce_ms = config.DEBOUNCE_MS if debounce_ms is None else debounce_ms

    async def ensure_groups(self) -> None:
        for s in range(self.shards):
            try:
                await self.r.xgroup_create(stream_key(s), GROUP, id="0", mkstream=True)
            except Exception as e:  # BUSYGROUP: already exists
                if "BUSYGROUP" not in str(e):
                    raise

    # ---- inbound -----------------------------------------------------------

    async def enqueue_inbound(self, user_id: str, text: str, message_id: str) -> bool:
        """Returns False if this provider message ID was already seen."""
        fresh = await self.r.set(
            f"wca:seen:{message_id}", 1, nx=True, ex=config.IDEMPOTENCY_TTL_S
        )
        if not fresh:
            return False
        item = json.dumps({"text": text, "message_id": message_id, "ts": _now_ms()})
        pipe = self.r.pipeline(transaction=True)
        pipe.rpush(f"wca:buf:{user_id}", item)
        pipe.set(f"wca:due:{user_id}", _now_ms() + self.debounce_ms)
        pipe.set(f"wca:sched:{user_id}", 1, nx=True)
        _, _, scheduled = await pipe.execute()
        if scheduled:
            await self.r.xadd(
                stream_key(shard_for(user_id, self.shards)), {"user_id": user_id}
            )
        return True

    async def read(
        self, shard: int, consumer: str, block_ms: int = 1000, count: int = 16
    ):
        resp = await self.r.xreadgroup(
            GROUP, consumer, {stream_key(shard): ">"}, count=count, block=block_ms
        )
        return [(eid, fields) for _, entries in resp or [] for eid, fields in entries]

    async def due_in_ms(self, user_id: str) -> int:
        due = await self.r.get(f"wca:due:{user_id}")
        return max(0, int(due or 0) - _now_ms())

    async def drain(self, user_id: str) -> list[dict[str, Any]]:
        pipe = self.r.pipeline(transaction=True)
        pipe.lrange(f"wca:buf:{user_id}", 0, -1)
        pipe.delete(f"wca:buf:{user_id}")
        pipe.delete(f"wca:sched:{user_id}")
        items, _, _ = await pipe.execute()
        return [json.loads(i) for i in items]

    async def retry_later(
        self, shard: int, entry_id: str, user_id: str, items: list[dict[str, Any]], error: str
    ) -> bool:
        """After a failed turn: put the items back in front and schedule a
        retry with exponential backoff, or dead-letter them once attempts run
        out. Attempts are counted per user (not per stream entry), so a user
        who keeps typing cannot reset the counter of a poison message.
        Returns True if dead-lettered."""
        attempt = await self.r.incr(f"wca:attempts:{user_id}")
        await self.r.expire(f"wca:attempts:{user_id}", 3600)
        if attempt >= config.MAX_DELIVERIES:
            await self.r.delete(f"wca:attempts:{user_id}")
            await self.dead_letter(shard, entry_id, user_id, items, error)
            return True
        pipe = self.r.pipeline(transaction=True)
        pipe.lpush(f"wca:buf:{user_id}", *[json.dumps(i) for i in reversed(items)])
        pipe.set(f"wca:due:{user_id}", _now_ms() + 250 * 2**attempt)
        pipe.set(f"wca:sched:{user_id}", 1, nx=True)
        *_, fresh = await pipe.execute()
        if fresh:  # else a message that arrived meanwhile already scheduled one
            await self.r.xadd(stream_key(shard), {"user_id": user_id})
        await self.ack(shard, entry_id)
        return False

    async def succeeded(self, user_id: str) -> None:
        await self.r.delete(f"wca:attempts:{user_id}")

    async def dead_letter(
        self, shard: int, entry_id: str, user_id: str, items: list[dict[str, Any]], error: str
    ) -> None:
        # Park the messages, and clear the scheduled flag so the user's next
        # message starts fresh instead of being stuck behind this one.
        items = items + await self.drain(user_id)
        await self.r.xadd(
            DLQ, {"user_id": user_id, "shard": shard, "entry": entry_id,
                  "items": json.dumps(items), "error": error[:500]}
        )  # fmt: skip
        await self.ack(shard, entry_id)

    async def ack(self, shard: int, entry_id: str) -> None:
        await self.r.xack(stream_key(shard), GROUP, entry_id)
        await self.r.xdel(stream_key(shard), entry_id)

    async def touch(self, shard: int, entry_id: str, consumer: str) -> None:
        """Heartbeat for an in-flight entry: resets its idle time without
        bumping the delivery counter, so slow turns are not reclaimed."""
        await self.r.xclaim(
            stream_key(shard), GROUP, consumer, min_idle_time=0, message_ids=[entry_id], justid=True
        )

    async def reclaim(
        self, shard: int, consumer: str, idle_ms: int = 30000, skip: set[str] | None = None
    ) -> list[tuple[str, dict[str, str]]]:
        """Crash recovery: take over entries whose worker stopped heart-beating.
        Failed turns do not come through here (see retry_later); an entry that
        keeps crashing its worker is dead-lettered after MAX_DELIVERIES."""
        pending = await self.r.xpending_range(
            stream_key(shard), GROUP, "-", "+", 100, idle=idle_ms
        )
        live = []
        for p in pending:
            eid = p["message_id"]
            if skip and eid in skip:
                continue
            claimed = await self.r.xclaim(
                stream_key(shard), GROUP, consumer, min_idle_time=idle_ms, message_ids=[eid]
            )
            if not claimed:
                continue  # someone else got it first
            fields = claimed[0][1]
            if p["times_delivered"] + 1 > config.MAX_DELIVERIES:
                await self.dead_letter(shard, eid, fields["user_id"], [], "worker crash loop")
            else:
                live.append((eid, fields))
        return live

    # ---- short-term context ------------------------------------------------

    async def push_turn(self, user_id: str, role: str, content: str) -> int:
        key = f"wca:ctx:{user_id}"
        await self.r.rpush(key, json.dumps({"role": role, "content": content}))
        return await self.r.llen(key)

    async def recent_turns(self, user_id: str) -> list[dict[str, str]]:
        return [json.loads(x) for x in await self.r.lrange(f"wca:ctx:{user_id}", 0, -1)]

    async def pop_oldest(self, user_id: str, n: int) -> list[dict[str, str]]:
        key = f"wca:ctx:{user_id}"
        pipe = self.r.pipeline(transaction=True)
        pipe.lrange(key, 0, n - 1)
        pipe.ltrim(key, n, -1)
        items, _ = await pipe.execute()
        return [json.loads(x) for x in items]

    async def get_summary(self, user_id: str) -> str:
        return (await self.r.get(f"wca:summary:{user_id}")) or ""

    async def set_summary(self, user_id: str, summary: str) -> None:
        await self.r.set(f"wca:summary:{user_id}", summary)

    # ---- outbound ----------------------------------------------------------

    async def outbox_push(self, user_id: str, text: str) -> None:
        await self.r.rpush(
            f"wca:outbox:{user_id}", json.dumps({"text": text, "ts": _now_ms()})
        )

    async def outbox_pop_all(self, user_id: str) -> list[dict[str, Any]]:
        pipe = self.r.pipeline(transaction=True)
        pipe.lrange(f"wca:outbox:{user_id}", 0, -1)
        pipe.delete(f"wca:outbox:{user_id}")
        items, _ = await pipe.execute()
        return [json.loads(i) for i in items]
