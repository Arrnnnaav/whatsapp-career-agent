# WhatsApp Career Agent: memory + matching

A job seeker chats with an agent on WhatsApp. The agent works out what they want, remembers it across weeks (including when they change their mind), and matches them to jobs it can explain.

Everything runs locally: Qwen3-4B and `nomic-embed-text` through Ollama, Postgres + pgvector, Redis.

```
WhatsApp (Twilio) ──► POST /webhook/twilio ──┐      signature check, ack in <50ms
Simulator        ──► POST /sim/messages   ──┤
                                             ▼
                    Redis: SET NX message-id (idempotency)
                           per-user buffer + debounce
                           stream shard = crc32(user) % N   (per-user ordering)
                                             ▼
                    Worker (one loop per shard, concurrent across users)
                           heartbeat while in flight, retry w/ backoff,
                           dead-letter after N failures, crash reclaim
                                             ▼
                    Agent turn
                      1. extract facts (schema-constrained JSON) ─► Postgres profile_facts (versioned)
                         + episodic notes ─► pgvector memories (deduped)
                      2. context = profile + recalled memories + rolling summary + last turns (Redis)
                      3. tool loop: search_jobs · save_feedback · schedule_followup
                      4. grounding guard: no claimed action without the tool, no job id not returned by a tool
                                             ▼
                    Matching: SQL hard filters ─► BM25 + vector (HNSW, iterative scan) ─► RRF ─► rerank
                              (skills, salary headroom, like/dislike similarity) with per-feature breakdown
```

## Design decisions

**Two memory stores, not one.** Facts you filter on (city, salary floor, skills, dealbreakers) are typed rows in `profile_facts`. A change of mind supersedes the old row instead of overwriting it, so history stays auditable and the answer is always the current value. Softer context ("burned out by night shifts at the last job") goes to pgvector and is recalled by similarity. Embeddings are the wrong tool for "at least 25 LPA": the retrieval eval shows what happens without hard filters.

**Short-term context lives in Redis.** The last 8 turns are kept verbatim. At 16 turns the oldest 8 are folded into a rolling summary. The full log is also in Postgres (`messages`), and every fact and memory points at the message it came from.

**The queue is built for how webhooks actually behave.**
- Providers retry, so the message ID is claimed with `SET NX`.
- People send three messages in a row, so a per-user buffer and debounce turn a burst into one LLM turn.
- Hashing users onto stream shards gives per-user ordering without distributed locks.
- A failed turn is re-queued in front of newer messages with exponential backoff, and dead-lettered after 3 attempts. The attempt counter is per user, so a user who keeps typing cannot reset a poison message.
- Worker crashes are recovered with `XPENDING` + `XCLAIM`. In-flight turns heartbeat (`XCLAIM JUSTID`), so slow turns are not mistaken for dead ones.

**Handling a small model's failures.** Structured outputs are schema-constrained (Ollama `format`), validated with Pydantic, repaired once by sending the validation error back, then retried on the next model in the fallback chain. Qwen3-4B also narrates actions it never took ("Job 12 marked as liked!") and invents listings. A deterministic guard catches both:
- a reply that claims a side effect without calling the tool;
- a reply that cites a job ID not returned by a tool.

The guard sends one corrective message, then forces the search itself, then falls back to a safe reply. Guard counters are reported by the eval.

## Results

All numbers come from the scripts in `eval/` and are saved to `eval/results/*.json`. The job catalog (1,200 jobs) and the conversations are synthetic, so these are controlled comparisons between approaches, not production accuracy. Hardware: RTX 3050 laptop GPU (4 GB).

### Retrieval ablation (`python -m eval.retrieval_eval`, 60 queries, k=10)

Queries are paraphrases ("I build server-side services"), not job-title words. Relevant = right role family and every hard constraint satisfied. Grade 2 also requires 2 or more matching skills.

| Method | nDCG@10 | Recall@10 | MRR | Right role family@10 | Top-10 breaking a hard constraint | p50 ms |
|---|---|---|---|---|---|---|
| bm25_only | 0.123 | 0.090 | 0.199 | 1.00 | 92% | 2 |
| vector_only | 0.087 | 0.087 | 0.228 | 0.82 | 90% | 89 |
| hybrid_rrf | 0.093 | 0.080 | 0.164 | 0.94 | 92% | 95 |
| vector+filters | 0.675 | 0.755 | 0.852 | 0.69 | 0% | 87 |
| hybrid+filters | 0.836 | 0.862 | 0.940 | 0.79 | 0% | 73 |
| full (hybrid+filters+rerank) | 0.927 | 0.860 | 0.992 | 0.79 | 0% | 81 |

What this shows:
- **Hard filters matter most.** Without them, about 90% of every method's top 10 breaks a salary, city, experience or dealbreaker constraint, however "similar" the text.
- **Hybrid fusion beats a single retriever** once the filters are on: 0.836 vs 0.675 nDCG for vector + filters.
- **The explainable reranker adds 0.09 nDCG** and puts a relevant job first 99% of the time (MRR 0.992).
- **On this synthetic catalog BM25 alone finds the right role family (1.00) more often than vectors (0.82).** Generated text is lexically clean. That is a reason to keep BM25 in the mix, not to drop it.

Latency is measured in-process on one machine, and most of it is embedding the query with Ollama.

### Queue under load (`python -m eval.queue_eval`, real Redis, LLM stubbed)

| | |
|---|---|
| Users sending concurrently | 200 |
| Messages sent | 1000 |
| Duplicate webhook deliveries injected / processed | 181 / 0 |
| Messages processed | 1000 / 1000 |
| Users whose messages were handled in exact order | 200 / 200 |
| Transient failures injected (all recovered) | 16 |
| Dead-lettered | 1 (the deliberate poison message) |

Repeated 2026-12-29 on a clean clone: 1000 of 1000 messages processed, 200 of 200 users in exact order, 182 duplicates injected and 0 processed, 21 injected failures all recovered. The retrieval table above also came out the same (final nDCG@10 0.927).

The first runs of this eval found three real bugs:
- Redis connection-pool exhaustion.
- Slow turns reclaimed as if their worker had died, which dead-lettered 55 healthy users.
- A retry path that could reset a poison message's attempt counter.

All three are fixed and covered by tests.

### Long-conversation memory (`python -m eval.memory_eval`)

4 scripted two-session conversations, 19 user messages each. Session-1 facts are pushed out of the verbatim window by filler; in session 2 one fact changes (city or salary), then 5 probe questions. String-match scoring, no LLM judge. The baseline replays the exact same recent-turn window with the long-term layer switched off.

| Probe | With memory layer | Same window, no memory layer |
|---|---|---|
| city | 100% | 100% |
| salary | 100% | 75% |
| skills | 100% | 0% |
| dealbreaker | 100% | 0% |
| name | 100% | 75% |
| **all probes** | **100%** | **50%** |

- Changed fact answered with the new value: 100% with memory vs 100% without; stale old value repeated: 0%.
- Stored profile fields exactly right at the end: 90% (city 100%, min_salary_lpa 100%, skills 75%, dealbreakers 75%, name 100%).
- Small sample (4 conversations, 20 probes); treat it as a smoke-level ablation.


## Run it

```bash
docker compose up -d                      # Postgres+pgvector :5433, Redis :6379
ollama pull qwen3:4b-instruct && ollama pull nomic-embed-text
pip install -r requirements.txt
python -m wca.seed                        # 1,200 jobs + embeddings
RUN_WORKER=1 uvicorn wca.api:app --port 8000

curl -XPOST localhost:8000/sim/messages -H 'content-type: application/json' \
     -d '{"user_id":"me","text":"hi, backend dev in Pune, need 20 LPA+"}'
curl localhost:8000/sim/outbox/me
curl localhost:8000/users/me/memory       # profile, summary, episodic memories
```

WhatsApp: set the `TWILIO_*` variables and point the Twilio sandbox webhook at `/webhook/twilio`.

Tests: `pytest` (29 unit tests with fakeredis and a mocked Ollama; the evals exercise the real stack).
