"""Queue consumer: one loop per stream shard, concurrent across users,
strictly ordered per user.

Run:  python -m wca.worker
"""

from __future__ import annotations

import asyncio
import logging
import os
import time

from wca import config
from wca.llm import stats
from wca.runtime import Runtime

log = logging.getLogger("wca.worker")

latencies_ms: list[int] = []  # webhook-accept -> reply-sent, per turn


class Worker:
    def __init__(
        self,
        rt: Runtime,
        name: str | None = None,
        reclaim_every_s: float = 10,
        reclaim_idle_ms: int = 30000,
    ):
        self.rt = rt
        self.reclaim_every_s = reclaim_every_s
        self.reclaim_idle_ms = reclaim_idle_ms
        self.name = name or f"worker-{os.getpid()}"
        self._locks: dict[str, asyncio.Lock] = {}
        # Entries this process is still working on. XAUTOCLAIM would otherwise
        # hand a slow (not failed) turn back to us and we would ack it early.
        self._inflight: set[str] = set()
        self._stop = asyncio.Event()

    def stop(self) -> None:
        self._stop.set()

    async def _heartbeat(self, shard: int, entry_id: str) -> None:
        while True:
            await asyncio.sleep(self.reclaim_idle_ms / 3000)
            try:
                await self.rt.bus.touch(shard, entry_id, self.name)
            except Exception:
                log.warning("heartbeat failed for %s", entry_id)

    async def _process(self, shard: int, entry_id: str, fields: dict[str, str]) -> None:
        hb = asyncio.create_task(self._heartbeat(shard, entry_id))
        try:
            await self._process_entry(shard, entry_id, fields)
        except Exception:
            # Not acked: crash recovery (reclaim) will pick it up again.
            stats["process_error"] += 1
            log.exception("unexpected error on entry %s", entry_id)
        finally:
            hb.cancel()

    async def _process_entry(
        self, shard: int, entry_id: str, fields: dict[str, str]
    ) -> None:
        user_id = fields["user_id"]
        lock = self._locks.setdefault(user_id, asyncio.Lock())
        async with lock:
            # Debounce: wait until the user has been quiet for DEBOUNCE_MS.
            while (wait := await self.rt.bus.due_in_ms(user_id)) > 0:
                await asyncio.sleep(wait / 1000)
            items = await self.rt.bus.drain(user_id)
            if not items:
                await self.rt.bus.ack(shard, entry_id)
                return
            try:
                result = await self.rt.agent.handle(user_id, [i["text"] for i in items])
                await self.rt.channel.send(user_id, result.reply)
            except Exception as e:
                stats["turn_failed"] += 1
                dead = await self.rt.bus.retry_later(
                    shard, entry_id, user_id, items, f"{type(e).__name__}: {e}"
                )
                stats["dead_lettered" if dead else "retried"] += 1
                log.warning("turn failed for %s%s", user_id,
                            ", dead-lettered" if dead else ", retrying")  # fmt: skip
                return
            await self.rt.bus.ack(shard, entry_id)
            await self.rt.bus.succeeded(user_id)
            first_ts = min(i["ts"] for i in items)
            latencies_ms.append(int(time.time() * 1000) - first_ts)
            stats["turns"] += 1
            stats["messages_batched"] += len(items)

    async def _shard_loop(self, shard: int) -> None:
        tasks: set[asyncio.Task] = set()
        last_reclaim = 0.0
        while not self._stop.is_set():
            entries = []
            try:
                if time.monotonic() - last_reclaim > self.reclaim_every_s:
                    entries += await self.rt.bus.reclaim(
                        shard, self.name, self.reclaim_idle_ms, skip=self._inflight
                    )
                    last_reclaim = time.monotonic()
                entries += await self.rt.bus.read(shard, self.name, block_ms=500)
            except Exception:  # Redis hiccup: back off, keep the loop alive
                stats["loop_error"] += 1
                log.exception("shard %d loop error", shard)
                await asyncio.sleep(1)
                continue
            for eid, fields in entries:
                if eid in self._inflight:
                    continue
                self._inflight.add(eid)
                t = asyncio.create_task(self._process(shard, eid, fields))
                t.add_done_callback(lambda _t, e=eid: self._inflight.discard(e))
                tasks.add(t)
                t.add_done_callback(tasks.discard)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def run(self) -> None:
        await asyncio.gather(*(self._shard_loop(s) for s in range(self.rt.bus.shards)))


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    rt = await Runtime.create()
    await rt.matcher.load()
    log.info("worker up: %d shards, debounce %dms", rt.bus.shards, config.DEBOUNCE_MS)
    try:
        await Worker(rt).run()
    finally:
        await rt.close()


if __name__ == "__main__":
    asyncio.run(main())
