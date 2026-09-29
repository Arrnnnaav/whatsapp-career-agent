"""Wires the components together; shared by the API, worker and evals."""

from __future__ import annotations

from dataclasses import dataclass

from psycopg_pool import AsyncConnectionPool
from redis.asyncio import Redis

from wca import config, db
from wca.agent import Agent
from wca.bus import Bus, connect
from wca.channels import Channel
from wca.llm import LLM
from wca.matching import Matcher
from wca.memory import MemoryStore


@dataclass
class Runtime:
    redis: Redis
    pool: AsyncConnectionPool
    llm: LLM
    bus: Bus
    memory: MemoryStore
    matcher: Matcher
    agent: Agent
    channel: Channel

    @classmethod
    async def create(
        cls, *, redis_url: str | None = None, long_term: bool = True, **bus_kw
    ) -> "Runtime":
        redis = connect(redis_url)
        pool = await db.open_pool()
        llm = LLM()
        bus = Bus(redis, **bus_kw)
        await bus.ensure_groups()
        memory = MemoryStore(pool, llm)
        matcher = Matcher(pool, llm)
        agent = Agent(llm, bus, memory, matcher, long_term=long_term)
        return cls(redis, pool, llm, bus, memory, matcher, agent, Channel(bus))

    async def close(self) -> None:
        await self.channel.aclose()
        await self.llm.aclose()
        await self.pool.close()
        await self.redis.aclose()
