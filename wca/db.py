"""Postgres connection pool (psycopg 3, async) with pgvector registered."""

from __future__ import annotations

from pathlib import Path

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from wca import config

_SCHEMA = Path(__file__).with_name("schema.sql")


async def _configure(conn: AsyncConnection) -> None:
    await register_vector_async(conn)
    conn.row_factory = dict_row


async def migrate(url: str | None = None) -> None:
    async with await AsyncConnection.connect(
        url or config.DATABASE_URL, autocommit=True
    ) as c:
        await c.execute(_SCHEMA.read_text())


async def open_pool(url: str | None = None) -> AsyncConnectionPool:
    await migrate(url)
    pool = AsyncConnectionPool(
        url or config.DATABASE_URL,
        min_size=1,
        max_size=8,
        configure=_configure,
        open=False,
    )
    await pool.open()
    return pool
