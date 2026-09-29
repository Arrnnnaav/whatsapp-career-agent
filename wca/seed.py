"""Load the synthetic job catalog with embeddings.  Run: python -m wca.seed"""

import asyncio
import time

from wca import db, jobs
from wca.llm import LLM


async def main() -> None:
    pool = await db.open_pool()
    llm = LLM()
    t0 = time.perf_counter()
    n = await jobs.seed(pool, llm)
    print(f"seeded {n} jobs in {time.perf_counter() - t0:.1f}s")
    await llm.aclose()
    await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
