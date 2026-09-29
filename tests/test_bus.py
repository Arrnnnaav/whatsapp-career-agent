import asyncio

import pytest
from fakeredis import FakeServer, aioredis

from wca import config
from wca.bus import DLQ, Bus, shard_for, stream_key


@pytest.fixture
async def bus():
    r = aioredis.FakeRedis(server=FakeServer(), decode_responses=True)
    b = Bus(r, shards=2, debounce_ms=50)
    await b.ensure_groups()
    yield b
    await r.aclose()


async def test_duplicate_message_id_is_dropped(bus):
    assert await bus.enqueue_inbound("u1", "hi", "SM1") is True
    assert await bus.enqueue_inbound("u1", "hi", "SM1") is False
    assert len(await bus.drain("u1")) == 1


async def test_burst_schedules_one_stream_entry_and_keeps_order(bus):
    for i in range(3):
        await bus.enqueue_inbound("u1", f"m{i}", f"SM{i}")
    entries = await bus.read(shard_for("u1", 2), "c1", block_ms=10)
    assert len(entries) == 1
    assert [i["text"] for i in await bus.drain("u1")] == ["m0", "m1", "m2"]


async def test_message_after_drain_schedules_new_entry(bus):
    await bus.enqueue_inbound("u1", "a", "SM1")
    await bus.read(shard_for("u1", 2), "c1", block_ms=10)
    await bus.drain("u1")
    await bus.enqueue_inbound("u1", "b", "SM2")
    entries = await bus.read(shard_for("u1", 2), "c1", block_ms=10)
    assert len(entries) == 1


async def test_debounce_moves_due_time_forward(bus):
    await bus.enqueue_inbound("u1", "a", "SM1")
    assert await bus.due_in_ms("u1") > 0
    await asyncio.sleep(0.06)
    assert await bus.due_in_ms("u1") == 0


async def test_retry_later_restores_order_and_schedules_retry(bus):
    await bus.enqueue_inbound("u1", "a", "SM1")
    shard = shard_for("u1", 2)
    [(eid, _)] = await bus.read(shard, "c1", block_ms=10)
    items = await bus.drain("u1")
    await bus.enqueue_inbound("u1", "b", "SM2")  # arrives while turn is failing
    dead = await bus.retry_later(shard, eid, "u1", items, error="boom")
    assert dead is False
    assert await bus.due_in_ms("u1") > 0  # backoff applied
    # "b" already scheduled an entry, so the retry must not add a second one
    [(eid2, _)] = await bus.read(shard, "c1", block_ms=10)
    assert eid2 != eid
    assert [i["text"] for i in await bus.drain("u1")] == ["a", "b"]


async def test_failures_exhaust_to_dead_letter_without_blocking_user(bus, monkeypatch):
    monkeypatch.setattr(config, "MAX_DELIVERIES", 2)
    await bus.enqueue_inbound("u1", "boom", "SM1")
    shard = shard_for("u1", 2)
    [(eid, _)] = await bus.read(shard, "c1", block_ms=10)
    items = await bus.drain("u1")
    assert await bus.retry_later(shard, eid, "u1", items, error="x") is False
    [(eid, _)] = await bus.read(shard, "c1", block_ms=10)
    items = await bus.drain("u1")
    assert await bus.retry_later(shard, eid, "u1", items, error="x") is True
    dead = await bus.r.xrange(DLQ)
    assert len(dead) == 1 and "boom" in dead[0][1]["items"]
    assert await bus.r.xlen(stream_key(shard)) == 0
    # fakeredis can reuse a same-millisecond ID once a stream is emptied by
    # XDEL (real Redis keeps its last ID), which hides the entry from ">".
    await asyncio.sleep(0.005)
    await bus.enqueue_inbound("u1", "again", "SM2")
    assert len(await bus.read(shard, "c1", block_ms=10)) == 1


async def test_reclaim_takes_over_crashed_entries_but_skips_inflight(bus):
    await bus.enqueue_inbound("u1", "a", "SM1")
    await bus.enqueue_inbound("u2", "b", "SM2")
    got = []
    for s in range(2):
        got += [(s, e) for e, _ in await bus.read(s, "dead-worker", block_ms=10)]
    inflight = {got[0][1]}
    await asyncio.sleep(0.02)
    reclaimed = []
    for s in range(2):
        reclaimed += [e for e, _ in await bus.reclaim(s, "c2", idle_ms=5, skip=inflight)]
    assert reclaimed == [got[1][1]]


async def test_short_term_pop_oldest(bus):
    for i in range(5):
        await bus.push_turn("u1", "user", f"t{i}")
    old = await bus.pop_oldest("u1", 2)
    assert [t["content"] for t in old] == ["t0", "t1"]
    assert [t["content"] for t in await bus.recent_turns("u1")] == ["t2", "t3", "t4"]
