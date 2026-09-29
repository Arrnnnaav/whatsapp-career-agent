"""Retrieval ablation: BM25 vs vector vs hybrid vs hybrid+filters vs full.

Ground truth: a job is relevant to a seeker if its (hidden) role family matches
and it satisfies every hard constraint; grade 2 if it also shares >= 2 of the
seeker's skills. Queries are written in paraphrase ("I build server-side
services") rather than job-title vocabulary. The catalog and labels are
synthetic, so read the numbers as a controlled comparison between methods,
not as real-world accuracy.

Run:  python -m eval.retrieval_eval
"""

from __future__ import annotations

import asyncio
import json
import random
import statistics
import time
from pathlib import Path

from wca.jobs import CITIES, FAMILIES, TAGS
from wca.matching import ndcg, violates
from wca.runtime import Runtime

K = 10
OUT = Path(__file__).parent / "results"

PARAPHRASE = {
    "backend": ["I build server-side services and APIs", "backend dev, databases and microservices"],
    "frontend": ["I make web interfaces that run in the browser", "UI work, building web apps"],
    "ml": ["I train deep learning models and build LLM applications", "machine learning engineering, deploying models"],
    "data_science": ["statistical modelling and experiments to answer product questions", "predictive modelling and experimentation"],
    "data_eng": ["I build data pipelines and warehouses", "ETL and streaming data infrastructure"],
    "devops": ["I run cloud infrastructure and deployment automation", "reliability, monitoring and infra as code"],
    "mobile": ["I build Android and iOS apps", "mobile app development"],
    "qa": ["I write automated tests and do quality assurance", "testing and automation"],
    "product": ["I define roadmaps and work with engineers on what to build", "product management"],
    "analyst": ["I build dashboards and business reports with SQL", "analytics and reporting"],
}  # fmt: skip

METHODS = {
    "bm25_only": dict(filters=False, bm25=True, vector=False, rerank=False),
    "vector_only": dict(filters=False, bm25=False, vector=True, rerank=False),
    "hybrid_rrf": dict(filters=False, bm25=True, vector=True, rerank=False),
    "vector+filters": dict(filters=True, bm25=False, vector=True, rerank=False),
    "hybrid+filters": dict(filters=True, bm25=True, vector=True, rerank=False),
    "full (hybrid+filters+rerank)": dict(
        filters=True, bm25=True, vector=True, rerank=True
    ),
}


def make_queries(jobs: list[dict], n: int = 60, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    fams = list(FAMILIES)
    out = []
    while len(out) < n:
        fam = fams[len(out) % len(fams)]
        exp = rng.randint(0, 8)
        profile = {
            "city": rng.choice(CITIES),
            "work_mode": rng.choices(["any", "hybrid", "remote"], weights=[6, 3, 1])[0],
            "experience_years": str(exp),
            "min_salary_lpa": str(
                round(FAMILIES[fam]["base"] + exp * 2.2 * rng.uniform(0.7, 1.1))
            ),
            "skills": rng.sample(FAMILIES[fam]["skills"], 2),
            "dealbreakers": [rng.choice(TAGS)] if rng.random() < 0.4 else [],
        }
        grades = {}
        for j in jobs:
            if j["family"] == fam and not violates(j, profile):
                grades[j["id"]] = (
                    2 if len(set(profile["skills"]) & set(j["skills"])) >= 2 else 1
                )
        if len(grades) < 3:
            continue
        text = f"{rng.choice(PARAPHRASE[fam])}; skills {', '.join(profile['skills'])}"
        out.append({"family": fam, "profile": profile, "query": text, "grades": grades})
    return out


async def main() -> None:
    rt = await Runtime.create()
    await rt.matcher.load()
    jobs = list(rt.matcher._jobs.values())
    queries = make_queries(jobs)
    results = {}
    for name, opts in METHODS.items():
        nd, rec, prec, viol, mrr, lat, topic = [], [], [], [], [], [], []
        for q in queries:
            t0 = time.perf_counter()
            matches = await rt.matcher.search(q["profile"], q["query"], k=K, **opts)
            lat.append((time.perf_counter() - t0) * 1000)
            ids = [m.job["id"] for m in matches]
            gains = [q["grades"].get(i, 0) for i in ids]
            nd.append(ndcg(gains, list(q["grades"].values()), K))
            hits = sum(1 for g in gains if g > 0)
            rec.append(hits / min(K, len(q["grades"])))
            prec.append(hits / K)
            topic.append(sum(m.job["family"] == q["family"] for m in matches) / K)
            viol.append(
                sum(violates(m.job, q["profile"]) for m in matches)
                / max(1, len(matches))
            )
            first = next((r for r, g in enumerate(gains) if g > 0), None)
            mrr.append(0 if first is None else 1 / (first + 1))
        lat.sort()
        results[name] = {
            "ndcg@10": round(statistics.mean(nd), 3),
            "recall@10": round(statistics.mean(rec), 3),
            "precision@10": round(statistics.mean(prec), 3),
            "mrr": round(statistics.mean(mrr), 3),
            # right kind of role, ignoring constraints: isolates semantic quality
            "topic_precision@10": round(statistics.mean(topic), 3),
            "constraint_violations@10": round(statistics.mean(viol), 3),
            "latency_p50_ms": round(lat[len(lat) // 2], 1),
            "latency_p95_ms": round(lat[int(len(lat) * 0.95) - 1], 1),
        }
        print(name, results[name])
    OUT.mkdir(exist_ok=True)
    payload = {"queries": len(queries), "jobs": len(jobs), "k": K, "methods": results}
    (OUT / "retrieval.json").write_text(json.dumps(payload, indent=2))
    await rt.close()


if __name__ == "__main__":
    asyncio.run(main())
