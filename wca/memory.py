"""Long-term memory: structured profile facts + episodic vector memories.

Two stores on purpose:
  * Facts you filter on (city, salary floor, skills) live in `profile_facts` as
    typed, versioned rows. Semantic search is the wrong tool for "min salary
    is 25 LPA": it must be exact, current, and overridable.
  * Softer context ("burned out at a startup with unpaid weekends") lives in
    `memories` with an embedding and is recalled by similarity.
"""

from __future__ import annotations

import re
from typing import Literal

from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field

from wca import config
from wca.llm import LLM, stats

SCALAR_KEYS = (
    "name",
    "target_role",
    "city",
    "work_mode",
    "min_salary_lpa",
    "experience_years",
    "notice_period_days",
)
LIST_KEYS = ("skills", "dealbreakers")
WORK_MODES = ("remote", "hybrid", "onsite", "any")

FactKey = Literal[
    "name",
    "target_role",
    "city",
    "work_mode",
    "min_salary_lpa",
    "experience_years",
    "notice_period_days",
    "skills",
    "dealbreakers",
]


class FactOp(BaseModel):
    op: Literal["set", "add", "remove"]
    key: FactKey
    value: str


class Extraction(BaseModel):
    facts: list[FactOp] = Field(default_factory=list)
    memories: list[str] = Field(default_factory=list)


EXTRACT_PROMPT = """You maintain a job seeker's profile from their chat messages.

Current profile (JSON): {profile}

Assistant's previous message: {prev}
User's new message(s): {msg}

Return operations ONLY for information the USER states or changes in the new message(s).
Keys and value formats:
- name, target_role: short text
- city: one Indian city name, e.g. "Bangalore", "Pune", "Gurgaon"
- work_mode: one of remote | hybrid | onsite | any
- min_salary_lpa: number in lakhs per annum, e.g. "25" (convert "25 lakh", "25L", "2.5M INR" -> 25)
- experience_years, notice_period_days: integer
- skills, dealbreakers: ONE item per operation, lowercase, e.g. "python", "night shifts"
Ops: "set" replaces a single-value key (use it when the user changes their mind), "add" appends one list item, "remove" drops one list item.
If the user changes their mind about a list item (e.g. "I'm fine with startups now"), use "remove".
"memories": 0-2 short third-person notes about context worth recalling weeks later that does not fit the keys (motivations, bad past experiences, constraints). Do not repeat profile facts. Usually empty.
If nothing new, return {{"facts": [], "memories": []}}."""


def normalize(key: str, value: str) -> str | None:
    """Canonical value for a key, or None if the value is invalid for it."""
    v = value.strip()
    if not v:
        return None
    if key in ("min_salary_lpa",):
        m = re.search(r"\d+(?:\.\d+)?", v.replace(",", ""))
        return f"{float(m.group()):g}" if m else None
    if key in ("experience_years", "notice_period_days"):
        m = re.search(r"\d+", v)
        return m.group() if m else None
    if key == "work_mode":
        v = v.lower().replace("on-site", "onsite").replace("wfh", "remote")
        return v if v in WORK_MODES else None
    if key == "city":
        return v.title()
    if key in LIST_KEYS:
        return v.lower()
    if key == "name":
        return v.title()
    return v


class MemoryStore:
    def __init__(self, pool: AsyncConnectionPool, llm: LLM):
        self.pool = pool
        self.llm = llm

    async def log_message(self, user_id: str, role: str, content: str) -> int:
        async with self.pool.connection() as c:
            cur = await c.execute(
                "INSERT INTO messages (user_id, role, content) VALUES (%s, %s, %s) RETURNING id",
                (user_id, role, content),
            )
            return (await cur.fetchone())["id"]

    async def profile(self, user_id: str) -> dict[str, str | list[str]]:
        async with self.pool.connection() as c:
            cur = await c.execute(
                "SELECT key, value FROM profile_facts "
                "WHERE user_id = %s AND superseded_at IS NULL ORDER BY id",
                (user_id,),
            )
            rows = await cur.fetchall()
        out: dict[str, str | list[str]] = {}
        for r in rows:
            if r["key"] in LIST_KEYS:
                out.setdefault(r["key"], []).append(r["value"])  # type: ignore[union-attr]
            else:
                out[r["key"]] = r["value"]
        return out

    async def apply(
        self, user_id: str, ops: list[FactOp], source_msg_id: int | None
    ) -> int:
        """Apply fact ops; returns the number of rows actually changed."""
        changed = 0
        async with self.pool.connection() as c, c.transaction():
            for op in ops:
                value = normalize(op.key, op.value)
                if value is None:
                    stats["fact_rejected"] += 1
                    continue
                cur = await c.execute(
                    "SELECT id, value FROM profile_facts "
                    "WHERE user_id = %s AND key = %s AND superseded_at IS NULL",
                    (user_id, op.key),
                )
                current = await cur.fetchall()
                values = {r["value"].lower(): r["id"] for r in current}
                if op.key in SCALAR_KEYS:
                    if (
                        op.op != "remove"
                        and value.lower() in values
                        and len(current) == 1
                    ):
                        continue
                    stale = [r["id"] for r in current]
                    if op.op == "remove" and not stale:
                        continue
                elif op.op == "remove":
                    stale = [values[value]] if value in values else []
                    if not stale:
                        continue
                else:  # add / set on a list key: add one item
                    if value in values:
                        continue
                    stale = []
                if stale:
                    await c.execute(
                        "UPDATE profile_facts SET superseded_at = now() WHERE id = ANY(%s)",
                        (stale,),
                    )
                if op.op != "remove":
                    await c.execute(
                        "INSERT INTO profile_facts (user_id, key, value, source_msg_id) "
                        "VALUES (%s, %s, %s, %s)",
                        (user_id, op.key, value, source_msg_id),
                    )
                changed += 1
        return changed

    async def extract(
        self, profile: dict, prev_assistant: str, user_text: str
    ) -> Extraction:
        prompt = EXTRACT_PROMPT.format(
            profile=profile or "{}", prev=prev_assistant or "(none)", msg=user_text
        )
        return await self.llm.structured(
            [{"role": "user", "content": prompt}], Extraction
        )

    async def remember(
        self, user_id: str, notes: list[str], source_msg_id: int | None
    ) -> int:
        notes = [n.strip() for n in notes if n.strip()]
        if not notes:
            return 0
        vecs = await self.llm.embed(notes)
        added = 0
        async with self.pool.connection() as c:
            for text, vec in zip(notes, vecs):
                cur = await c.execute(
                    "SELECT 1 - (embedding <=> %s::vector) AS sim FROM memories "
                    "WHERE user_id = %s ORDER BY embedding <=> %s::vector LIMIT 1",
                    (vec, user_id, vec),
                )
                row = await cur.fetchone()
                if row and row["sim"] >= config.EPISODIC_DEDUPE_SIM:
                    stats["memory_deduped"] += 1
                    continue
                await c.execute(
                    "INSERT INTO memories (user_id, text, embedding, source_msg_id) "
                    "VALUES (%s, %s, %s::vector, %s)",
                    (user_id, text, vec, source_msg_id),
                )
                added += 1
        return added

    async def recall(
        self, user_id: str, query_vec: list[float], k: int | None = None
    ) -> list[str]:
        async with self.pool.connection() as c:
            cur = await c.execute(
                "SELECT text FROM memories WHERE user_id = %s "
                "ORDER BY embedding <=> %s::vector LIMIT %s",
                (user_id, query_vec, k or config.EPISODIC_TOP_K),
            )
            return [r["text"] for r in await cur.fetchall()]
