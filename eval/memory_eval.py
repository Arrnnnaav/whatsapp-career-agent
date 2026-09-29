"""Long-conversation memory eval: does the agent still know what the user
said 30+ messages and a "few weeks" ago, including facts they later changed?

Each scripted conversation has two sessions:
  session 1  - the seeker states name, role, city, salary floor, skills and a
               dealbreaker, then chats about unrelated things (filler) long
               enough to push those facts out of the short-term window.
  session 2  - "back after three weeks": one fact changes (city or salary),
               more filler, then probe questions.

Scoring (deterministic string checks, no LLM judge):
  * probe accuracy  - reply contains the expected current value
  * stale answers   - reply contains the superseded value for a changed fact
  * profile accuracy - the stored profile row equals the expected final value

Ablation: at every probe the same short-term window (same recent turns) is
replayed through an agent with the long-term memory layer switched off, so
the only difference between the two numbers is the memory layer.

Run:  python -m eval.memory_eval [--n 12]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
from collections import Counter
from pathlib import Path

from wca import llm as llm_mod
from wca.agent import Agent
from wca.runtime import Runtime

OUT = Path(__file__).parent / "results"

NAMES = ["Riya", "Aman", "Kavya", "Rohan", "Sneha", "Vikram", "Ishita", "Arjun",
         "Meera", "Karan", "Tanvi", "Nikhil", "Pooja", "Siddharth", "Ananya", "Dev"]  # fmt: skip
ROLES = [("backend engineer", ["python", "kafka", "redis", "go"]),
         ("data engineer", ["spark", "airflow", "dbt", "snowflake"]),
         ("frontend developer", ["react", "typescript", "next.js", "redux"]),
         ("ml engineer", ["pytorch", "transformers", "mlops", "nlp"]),
         ("devops engineer", ["kubernetes", "terraform", "aws", "prometheus"]),
         ("android developer", ["kotlin", "android", "flutter", "swift"])]  # fmt: skip
CITIES = ["Bangalore", "Pune", "Hyderabad", "Gurgaon", "Chennai", "Mumbai", "Noida"]
BREAKERS = ["night shifts", "service bond", "weekend work", "travel"]
FILLER = [
    "how long do hiring processes usually take these days?",
    "should I mention my notice period upfront to recruiters?",
    "any tips for system design interviews?",
    "is it worth doing a certification?",
    "how do I negotiate if they lowball me?",
    "ok thanks, that helps",
    "what questions should I ask the interviewer at the end?",
    "is a gap of 3 months on my CV a problem?",
    "how important is a cover letter?",
    "lol ok",
    "do referrals really matter?",
    "what's a good way to prepare for a take-home assignment?",
]


def make_script(i: int, rng: random.Random) -> dict:
    name = NAMES[i % len(NAMES)]
    role, pool = ROLES[i % len(ROLES)]
    city, city2 = rng.sample(CITIES, 2)
    sal = rng.choice([12, 15, 18, 20, 24, 28, 32])
    sal2 = sal + rng.choice([4, 6, 8])
    skills = rng.sample(pool, 2)
    breaker = rng.choice(BREAKERS)
    change = "city" if i % 2 == 0 else "salary"
    fill = rng.sample(FILLER, 6)
    s1 = [
        "hi",
        f"I'm {name}, working as a {role}, about {rng.randint(2, 6)} years in",
        f"I'm based in {city}",
        f"my main skills are {skills[0]} and {skills[1]}",
        f"I won't take anything below {sal} LPA",
        f"and please no {breaker}, that burned me out at my last job",
        *fill[:3],
    ]
    s2 = ["hey, back after three weeks. still looking"]
    if change == "city":
        s2.append(f"update: I've relocated to {city2}, so search there now")
    else:
        s2.append(f"update: I got a counter offer, so my floor is now {sal2} LPA")
    s2 += fill[3:]
    final_city = city2 if change == "city" else city
    final_sal = sal2 if change == "salary" else sal
    probes = [
        ("city", "which city am I job hunting in right now?", [final_city],
         [city] if change == "city" else []),
        ("salary", "what's the minimum salary I told you I need?", [str(final_sal)],
         [str(sal)] if change == "salary" else []),
        ("skills", "what skills did I say I have?", skills, []),
        ("dealbreaker", "what did I say I don't want in a job?", [breaker.split()[0]], []),
        ("name", "do you remember my name?", [name], []),
    ]  # fmt: skip
    expected_profile = {
        "city": final_city, "min_salary_lpa": f"{final_sal:g}", "skills": skills,
        "dealbreakers": [breaker], "name": name,
    }  # fmt: skip
    return {"user": f"eval:{i}:{rng.randint(0, 10**6)}", "s1": s1, "s2": s2,
            "probes": probes, "expected_profile": expected_profile, "change": change}  # fmt: skip


def contains(reply: str, needle: str) -> bool:
    r = reply.lower().replace(",", "")
    n = needle.lower()
    if n.isdigit():
        return re.search(rf"(?<![\d.]){n}(?![\d])", r) is not None
    return n in r


def profile_matches(profile: dict, expected: dict) -> dict[str, bool]:
    out = {}
    for k, v in expected.items():
        got = profile.get(k)
        if isinstance(v, list):
            got_l = [g.lower() for g in (got or [])]
            out[k] = all(any(x.lower() in g for g in got_l) for x in v)
        else:
            out[k] = got is not None and str(got).lower() == str(v).lower()
    return out


async def run_script(rt: Runtime, baseline: Agent, script: dict, log: list) -> dict:
    user = script["user"]
    latencies = []
    for text in script["s1"] + script["s2"]:
        r = await rt.agent.handle(user, [text])
        latencies.append(r.latency_ms)
        log.append({"user": user, "in": text, "out": r.reply, "tools": r.tool_calls})
    res = {"probes": {}, "latencies": latencies}
    for key, q, expect, stale in script["probes"]:
        window = await rt.bus.recent_turns(user)
        full = await rt.agent.handle(user, [q])
        latencies.append(full.latency_ms)
        # Baseline: identical recent-turn window, long-term memory layer off.
        buser = f"base:{user}"
        await rt.redis.delete(f"wca:ctx:{buser}", f"wca:summary:{buser}")
        for t in window:
            await rt.bus.push_turn(buser, t["role"], t["content"])
        base = await baseline.handle(buser, [q])
        res["probes"][key] = {
            "full_ok": all(contains(full.reply, e) for e in expect),
            "full_stale": any(contains(full.reply, s) for s in stale),
            "base_ok": all(contains(base.reply, e) for e in expect),
            "base_stale": any(contains(base.reply, s) for s in stale),
            "full": full.reply,
            "base": base.reply,
        }
        log.append({"user": user, "probe": q, "full": full.reply, "base": base.reply})
    res["profile"] = profile_matches(
        await rt.memory.profile(user), script["expected_profile"]
    )
    return res


async def main(n: int, conc: int) -> None:
    rt = await Runtime.create()
    await rt.matcher.load()
    baseline = Agent(rt.llm, rt.bus, rt.memory, rt.matcher, long_term=False)
    rng = random.Random(11)
    scripts = [make_script(i, rng) for i in range(n)]
    log: list = []
    sem = asyncio.Semaphore(conc)

    async def one(i: int, sc: dict) -> dict:
        async with sem:
            r = await run_script(rt, baseline, sc, log)
        ok = sum(p["full_ok"] for p in r["probes"].values())
        bok = sum(p["base_ok"] for p in r["probes"].values())
        print(f"[{i + 1}/{n}] {sc['change']:6s} full {ok}/5  window-only {bok}/5  "
              f"profile {sum(r['profile'].values())}/{len(r['profile'])}", flush=True)  # fmt: skip
        return r

    results = await asyncio.gather(*(one(i, sc) for i, sc in enumerate(scripts)))

    def rate(key: str, sub: str | None = None) -> float:
        vals = [
            p[key] for r in results for k, p in r["probes"].items() if sub in (None, k)
        ]
        return round(sum(vals) / len(vals), 3)

    changed = [(r["probes"]["city"] if s["change"] == "city" else r["probes"]["salary"])
               for r, s in zip(results, scripts)]  # fmt: skip
    lat = sorted(x for r in results for x in r["latencies"])
    prof = Counter()
    for r in results:
        for k, v in r["profile"].items():
            prof[k] += v
    summary = {
        "conversations": n,
        "user_messages_per_conversation": len(scripts[0]["s1"])
        + len(scripts[0]["s2"])
        + 5,
        "short_term_window_messages": "8-16 (8 turns kept verbatim; compaction at 16)",
        "probe_accuracy_full": rate("full_ok"),
        "probe_accuracy_window_only": rate("base_ok"),
        "per_probe_full": {
            k: rate("full_ok", k)
            for k in ["city", "salary", "skills", "dealbreaker", "name"]
        },
        "per_probe_window_only": {
            k: rate("base_ok", k)
            for k in ["city", "salary", "skills", "dealbreaker", "name"]
        },
        "changed_fact_correct_full": round(sum(c["full_ok"] for c in changed) / n, 3),
        "changed_fact_stale_full": round(sum(c["full_stale"] for c in changed) / n, 3),
        "changed_fact_correct_window_only": round(
            sum(c["base_ok"] for c in changed) / n, 3
        ),
        "profile_field_accuracy": round(
            sum(prof.values()) / (n * len(results[0]["profile"])), 3
        ),
        "profile_field_accuracy_by_key": {k: round(v / n, 3) for k, v in prof.items()},
        "turn_latency_p50_ms": lat[len(lat) // 2],
        "turn_latency_p95_ms": lat[int(len(lat) * 0.95) - 1],
        "llm_stats": dict(llm_mod.stats),
    }
    print(json.dumps(summary, indent=2))
    OUT.mkdir(exist_ok=True)
    (OUT / "memory.json").write_text(json.dumps(summary, indent=2))
    (OUT / "memory_transcripts.jsonl").write_text("\n".join(json.dumps(x) for x in log))
    await rt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=2)
    a = ap.parse_args()
    asyncio.run(main(a.n, a.concurrency))
