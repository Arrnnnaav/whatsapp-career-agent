"""One conversational turn: remember, retrieve, call tools, reply."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from wca import config
from wca.bus import Bus
from wca.llm import LLM, parse_tool_args, stats
from wca.matching import Matcher
from wca.memory import MemoryStore

SYSTEM = """You are Kaam, a career agent chatting with a job seeker on WhatsApp.
Style: short WhatsApp messages (under 90 words), warm, no markdown headers, at most one question per message.

What you know about the user (trust this over anything else; it is kept up to date):
PROFILE: {profile}
EARLIER CONTEXT: {summary}
RELEVANT MEMORIES: {memories}
JOBS YOU LAST SHOWED (in the order the user saw them): {shown}

Rules:
- When asked about their own details (city, salary, skills, what they don't want), answer from PROFILE / MEMORIES. If it is not there, say you don't know yet.
- Only mention jobs returned by the search_jobs tool, and keep each job's "[job N]" tag when listing them. Never invent jobs, companies or salaries.
- Call search_jobs when the user wants roles/openings or when role, city and salary are known and they ask what's available.
- If role, city or minimum salary is missing and the user wants jobs, ask for the single most important missing one.
- When the user reacts to a specific job ("love job 12", "not the second one"), resolve it using JOBS YOU LAST SHOWED and call save_feedback with that job id.
- Never say you saved, scheduled or searched something unless you called the tool in this turn.
- If the user asks you to check back later, call schedule_followup."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_jobs",
            "description": "Search open jobs matching the user's profile. Hard filters (city, salary floor, experience, dealbreakers) come from the profile automatically.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What kind of role/work to look for, in the user's words plus key skills."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_feedback",
            "description": "Record that the user liked or disliked a specific job.",
            "parameters": {
                "type": "object",
                "properties": {"job_id": {"type": "integer"}, "liked": {"type": "boolean"}},
                "required": ["job_id", "liked"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_followup",
            "description": "Schedule a check-in message to the user after some days.",
            "parameters": {
                "type": "object",
                "properties": {"days": {"type": "integer"}, "note": {"type": "string"}},
                "required": ["days", "note"],
            },
        },
    },
]  # fmt: skip

MAX_TOOL_ROUNDS = 3
log = logging.getLogger("wca.agent")

# Replies that claim a side effect, and the tool that must back each claim.
# Small models often narrate an action instead of calling the tool.
CLAIMS = {
    "save_feedback": re.compile(
        r"\b(saved|noted|marked|recorded)\b.*\b(feedback|liked?|job)\b|\bmarked as\b", re.I
    ),
    "schedule_followup": re.compile(r"\b(scheduled|i'?ll (check|ping|follow) (in|back|up))\b", re.I),
    "search_jobs": re.compile(r"\b(let me (find|search|look)|i'?ll (find|search|look)|searching)\b", re.I),
}


JOB_TAG = re.compile(r"\[job (\d+)\]", re.I)
_JOB_REF = re.compile(r"\bjob\s*#?\s*(\d+)", re.I)
GROUNDING_FALLBACK = "Sorry, I couldn't pull up matching jobs just now. Want me to try a broader search?"


def cited_job_ids(reply: str) -> set[int]:
    return {int(x) for x in _JOB_REF.findall(reply)}


def unbacked_claims(reply: str, called: list[str]) -> list[str]:
    return [tool for tool, pat in CLAIMS.items() if tool not in called and pat.search(reply)]


@dataclass
class TurnResult:
    reply: str
    tool_calls: list[str] = field(default_factory=list)
    facts_changed: int = 0
    memories_added: int = 0
    latency_ms: int = 0


class Agent:
    def __init__(
        self,
        llm: LLM,
        bus: Bus,
        memory: MemoryStore,
        matcher: Matcher,
        *,
        long_term: bool = True,
    ):
        self.llm = llm
        self.bus = bus
        self.mem = memory
        self.matcher = matcher
        self.long_term = long_term  # False = short-term window only (eval baseline)

    async def _feedback(self, user_id: str) -> dict[int, int]:
        async with self.mem.pool.connection() as c:
            cur = await c.execute(
                "SELECT job_id, signal FROM feedback WHERE user_id = %s", (user_id,)
            )
            return {r["job_id"]: r["signal"] for r in await cur.fetchall()}

    async def _run_tool(
        self, user_id: str, name: str, args: dict[str, Any], profile: dict
    ) -> str:
        if name == "search_jobs":
            fb = await self._feedback(user_id)
            shown = {int(x) for x in await self.bus.r.smembers(f"wca:shown:{user_id}")}
            disliked = {j for j, s in fb.items() if s < 0}
            query = str(args.get("query") or profile.get("target_role") or "jobs")
            skills = " ".join(profile.get("skills", []) or [])
            matches = await self.matcher.search(
                profile, f"{query} {profile.get('target_role', '')} {skills}".strip(),
                k=3, feedback=fb, exclude=disliked | shown,
            )  # fmt: skip
            if not matches:
                return "No jobs match the current filters. Suggest relaxing city, salary or dealbreakers."
            await self.bus.r.sadd(
                f"wca:shown:{user_id}", *[m.job["id"] for m in matches]
            )
            return "\n".join(m.explain() for m in matches)
        if name == "save_feedback":
            job_id, liked = int(args["job_id"]), bool(args["liked"])
            if not self.matcher.job(job_id):
                return f"No job with id {job_id}."
            async with self.mem.pool.connection() as c:
                await c.execute(
                    "INSERT INTO feedback (user_id, job_id, signal) VALUES (%s, %s, %s) "
                    "ON CONFLICT (user_id, job_id) DO UPDATE SET signal = EXCLUDED.signal",
                    (user_id, job_id, 1 if liked else -1),
                )
            return f"Saved: user {'liked' if liked else 'disliked'} job {job_id}. Future searches use this."
        if name == "schedule_followup":
            days = max(1, min(60, int(args.get("days", 7))))
            async with self.mem.pool.connection() as c:
                await c.execute(
                    "INSERT INTO followups (user_id, due_at, note) VALUES (%s, now() + make_interval(days => %s), %s)",
                    (user_id, days, str(args.get("note", ""))[:300]),
                )
            return f"Follow-up scheduled in {days} days."
        return f"Unknown tool {name}."

    async def _compact(self, user_id: str) -> None:
        n = config.SHORT_TERM_TURNS
        if await self.bus.r.llen(f"wca:ctx:{user_id}") < 2 * n:
            return
        old = await self.bus.pop_oldest(user_id, n)
        prev = await self.bus.get_summary(user_id)
        transcript = "\n".join(f"{t['role']}: {t['content']}" for t in old)
        msg = await self.llm.chat([{
            "role": "user",
            "content": "Update this running summary of a job-seeker chat. Keep it under 120 words, "
            f"factual, third person.\nCurrent summary: {prev or '(empty)'}\nNew messages:\n{transcript}",
        }])  # fmt: skip
        await self.bus.set_summary(user_id, msg.get("content", prev).strip())
        stats["compactions"] += 1

    async def handle(self, user_id: str, texts: list[str]) -> TurnResult:
        t0 = time.perf_counter()
        user_text = "\n".join(texts)
        turns = await self.bus.recent_turns(user_id)
        prev = next(
            (t["content"] for t in reversed(turns) if t["role"] == "assistant"), ""
        )
        msg_id = await self.mem.log_message(user_id, "user", user_text)

        result = TurnResult(reply="")
        profile: dict = {}
        memories: list[str] = []
        summary = ""
        if self.long_term:
            profile = await self.mem.profile(user_id)
            extraction, qvec = await asyncio.gather(
                self.mem.extract(profile, prev, user_text), self.llm.embed([user_text])
            )
            result.facts_changed = await self.mem.apply(
                user_id, extraction.facts, msg_id
            )
            result.memories_added = await self.mem.remember(
                user_id, extraction.memories, msg_id
            )
            profile = await self.mem.profile(user_id)
            memories = await self.mem.recall(user_id, qvec[0])
            summary = await self.bus.get_summary(user_id)

        shown = json.loads(await self.bus.r.get(f"wca:lastshown:{user_id}") or "[]")
        system = SYSTEM.format(
            profile=json.dumps(profile) if profile else "(nothing yet)",
            summary=summary or "(none)",
            memories="; ".join(memories) or "(none)",
            shown=" | ".join(s.split(" | ")[0] for s in shown) or "(none)",
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}, *turns]
        messages.append({"role": "user", "content": user_text})

        reply = ""
        valid_ids = {int(x) for line in shown for x in JOB_TAG.findall(line)}
        corrections = 0
        for _ in range(MAX_TOOL_ROUNDS + 2):
            msg = await self.llm.chat(messages, tools=TOOLS)
            calls = msg.get("tool_calls") or []
            if not calls:
                reply = (msg.get("content") or "").strip()
                missing = unbacked_claims(reply, result.tool_calls)
                invented = cited_job_ids(reply) - valid_ids
                if not (missing or invented):
                    break
                stats["guard:unbacked_claim" if missing else "guard:invented_job"] += 1
                log.info("guard: missing=%s invented=%s reply=%r", missing, sorted(invented), reply[:200])
                if corrections == 0:
                    # First: tell the model what is wrong and let it fix itself.
                    problem = (
                        f"you did not call {', '.join(missing)}" if missing
                        else f"job ids {sorted(invented)} were not returned by search_jobs"
                    )  # fmt: skip
                    messages += [
                        {"role": "assistant", "content": reply},
                        {"role": "system", "content": f"Your reply is not grounded: {problem}. Call the tool now "
                         "if the user asked for it; otherwise rewrite the reply without it. Never invent jobs."},
                    ]  # fmt: skip
                elif corrections == 1 and "search_jobs" not in result.tool_calls:
                    # Still ungrounded: run the search ourselves and make it answer from real results.
                    stats["guard:forced_search"] += 1
                    calls = [{"function": {"name": "search_jobs", "arguments": {"query": user_text}}}]
                    messages.append({"role": "assistant", "content": "", "tool_calls": calls})
                else:
                    stats["guard:failed"] += 1
                    reply = GROUNDING_FALLBACK
                    break
                corrections += 1
                if not calls:
                    continue
            else:
                messages.append({"role": "assistant", "content": msg.get("content", ""), "tool_calls": calls})
            for call in calls:
                fn = call.get("function", {})
                name, args = fn.get("name", ""), parse_tool_args(fn.get("arguments"))
                result.tool_calls.append(name)
                stats[f"tool:{name}"] += 1
                try:
                    out = await self._run_tool(user_id, name, args, profile)
                except Exception as e:  # tool errors go back to the model, not the user
                    stats["tool_error"] += 1
                    log.warning("tool %s(%s) failed: %r", name, args, e)
                    out = f"Tool error: {type(e).__name__}: {e}"
                valid_ids |= {int(x) for x in JOB_TAG.findall(out)}
                messages.append({"role": "tool", "content": out, "tool_name": name})
        if not reply:
            stats["empty_reply"] += 1
            reply = "Sorry, I got stuck there. Could you say that again?"

        await self.bus.push_turn(user_id, "user", user_text)
        await self.bus.push_turn(user_id, "assistant", reply)
        await self.mem.log_message(user_id, "assistant", reply)
        await self._compact(user_id)
        result.reply = reply
        result.latency_ms = int((time.perf_counter() - t0) * 1000)
        return result
