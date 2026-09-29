"""Job matching: SQL hard filters -> BM25 + vector retrieval -> RRF -> rerank.

Why each stage exists:
  * Hard filters (city, salary floor, experience, dealbreakers) are exact
    constraints. Embeddings cannot enforce "at least 25 LPA" or "not Pune";
    a vector-only ranker happily returns a great-sounding job that violates
    them. The eval measures this as the constraint-violation rate.
  * BM25 catches exact tokens (Kafka, Flutter, dbt) that embeddings blur.
  * Vectors catch paraphrase ("server-side" ~ "backend") that BM25 misses.
  * Reciprocal-rank fusion combines ranks without calibrating raw scores.
  * The reranker adds explainable features (skill overlap, salary headroom,
    similarity to jobs the user liked/disliked) and returns the breakdown, so
    every ranking can be defended.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

SKILL_ALIASES = {
    "golang": "go", "k8s": "kubernetes", "postgres": "postgresql", "js": "javascript",
    "ts": "typescript", "ml": "machine learning", "reactjs": "react", "react.js": "react",
    "nextjs": "next.js", "llm": "llms", "large language models": "llms",
    "sklearn": "scikit-learn", "powerbi": "power bi", "rest": "rest apis",
}  # fmt: skip

RRF_K = 60
WEIGHTS = {"retrieval": 0.5, "skills": 0.3, "salary": 0.1, "feedback": 0.2}

_TOKEN = re.compile(r"[a-z0-9+#./]+")


def tokenize(text: str) -> list[str]:
    return [SKILL_ALIASES.get(t, t) for t in _TOKEN.findall(text.lower())]


def canon_skill(s: str) -> str:
    s = s.strip().lower()
    return SKILL_ALIASES.get(s, s)


def rrf(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, job_id in enumerate(ranking):
            scores[job_id] = scores.get(job_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


@dataclass
class Match:
    job: dict[str, Any]
    score: float
    parts: dict[str, float] = field(default_factory=dict)
    matched_skills: list[str] = field(default_factory=list)

    def explain(self) -> str:
        j = self.job
        bits = [f"{j['title']} at {j['company']}, {j['city']} ({j['work_mode']})",
                f"{j['min_salary_lpa']:g}-{j['max_salary_lpa']:g} LPA"]  # fmt: skip
        if self.matched_skills:
            bits.append("matches " + ", ".join(self.matched_skills))
        why = ", ".join(f"{k} {v:+.2f}" for k, v in self.parts.items())
        return (
            f"[job {j['id']}] " + "; ".join(bits) + f" | score {self.score:.2f} ({why})"
        )


def filter_sql(profile: dict[str, Any]) -> tuple[str, list[Any]]:
    clauses, params = [], []
    mode = profile.get("work_mode")
    city = profile.get("city")
    if mode == "remote":
        clauses.append("work_mode = 'remote'")
    elif city:
        clauses.append("(city = %s OR work_mode = 'remote')")
        params.append(city)
    if profile.get("min_salary_lpa"):
        clauses.append("max_salary_lpa >= %s")
        params.append(float(profile["min_salary_lpa"]))
    if (
        profile.get("experience_years") is not None
        and profile.get("experience_years") != ""
    ):
        clauses.append("exp_min <= %s AND exp_max >= %s")
        y = int(profile["experience_years"])
        params += [y, y]
    breakers = [d for d in profile.get("dealbreakers", []) or []]
    if breakers:
        clauses.append("NOT (tags && %s::text[])")
        params.append(breakers)
    return (" AND ".join(clauses) or "TRUE"), params


def violates(job: dict[str, Any], profile: dict[str, Any]) -> bool:
    """Same constraints as filter_sql, in Python, for measuring violations."""
    mode, city = profile.get("work_mode"), profile.get("city")
    if mode == "remote" and job["work_mode"] != "remote":
        return True
    if (
        mode != "remote"
        and city
        and job["city"] != city
        and job["work_mode"] != "remote"
    ):
        return True
    if profile.get("min_salary_lpa") and job["max_salary_lpa"] < float(
        profile["min_salary_lpa"]
    ):
        return True
    y = profile.get("experience_years")
    if y not in (None, "") and not (job["exp_min"] <= int(y) <= job["exp_max"]):
        return True
    return bool(set(profile.get("dealbreakers", []) or []) & set(job["tags"]))


class Matcher:
    def __init__(self, pool, llm):
        self.pool = pool
        self.llm = llm
        self._bm25: BM25Okapi | None = None
        self._ids: list[int] = []
        self._jobs: dict[int, dict[str, Any]] = {}

    async def load(self) -> None:
        async with self.pool.connection() as c:
            cur = await c.execute(
                "SELECT id, title, company, city, work_mode, min_salary_lpa, max_salary_lpa, "
                "exp_min, exp_max, skills, tags, description, family, embedding FROM jobs ORDER BY id"
            )
            rows = await cur.fetchall()
        self._jobs = {r["id"]: r for r in rows}
        self._ids = [r["id"] for r in rows]
        self._bm25 = BM25Okapi(
            [
                tokenize(f"{r['title']} {' '.join(r['skills'])} {r['description']}")
                for r in rows
            ]
        )

    def job(self, job_id: int) -> dict[str, Any] | None:
        return self._jobs.get(job_id)

    async def _candidates(self, profile: dict[str, Any]) -> set[int]:
        where, params = filter_sql(profile)
        async with self.pool.connection() as c:
            cur = await c.execute(f"SELECT id FROM jobs WHERE {where}", params)
            return {r["id"] for r in await cur.fetchall()}

    def _bm25_rank(self, query: str, allowed: set[int] | None, n: int) -> list[int]:
        scores = self._bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)
        out = []
        for i in order:
            jid = self._ids[i]
            if scores[i] <= 0:
                break
            if allowed is None or jid in allowed:
                out.append(jid)
                if len(out) == n:
                    break
        return out

    async def _vector_rank(
        self, qvec: list[float], profile: dict | None, n: int
    ) -> list[int]:
        where, params = filter_sql(profile) if profile is not None else ("TRUE", [])
        async with self.pool.connection() as c, c.transaction():
            # With a selective WHERE, a plain HNSW scan returns only the
            # ef_search nearest rows and then filters them, often leaving far
            # fewer than n. Iterative scan keeps walking the graph until
            # enough rows pass the filter (pgvector >= 0.8).
            await c.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            await c.execute("SET LOCAL hnsw.ef_search = 200")
            cur = await c.execute(
                f"SELECT id FROM jobs WHERE {where} ORDER BY embedding <=> %s::vector LIMIT %s",
                [*params, qvec, n],
            )
            return [r["id"] for r in await cur.fetchall()]

    async def search(
        self,
        profile: dict[str, Any],
        query: str,
        k: int = 5,
        *,
        filters: bool = True,
        bm25: bool = True,
        vector: bool = True,
        rerank: bool = True,
        feedback: dict[int, int] | None = None,
        exclude: set[int] | None = None,
        pool_size: int = 100,
    ) -> list[Match]:
        if self._bm25 is None:
            await self.load()
        allowed = await self._candidates(profile) if filters else None
        rankings: list[list[int]] = []
        if bm25:
            rankings.append(self._bm25_rank(query, allowed, pool_size))
        if vector:
            qvec = (await self.llm.embed([query]))[0]
            rankings.append(
                await self._vector_rank(qvec, profile if filters else None, pool_size)
            )
        fused = rrf(rankings)
        if exclude:
            fused = {j: s for j, s in fused.items() if j not in exclude}
        if not fused:
            return []
        top = max(fused.values())

        want = {canon_skill(s) for s in profile.get("skills", []) or []}
        floor = float(profile.get("min_salary_lpa") or 0)
        liked = [
            np.asarray(self._jobs[j]["embedding"])
            for j, s in (feedback or {}).items()
            if s > 0 and j in self._jobs
        ]
        disliked = [np.asarray(self._jobs[j]["embedding"]) for j, s in (feedback or {}).items() if s < 0 and j in self._jobs]  # fmt: skip
        like_c = np.mean(liked, axis=0) if liked else None
        dislike_c = np.mean(disliked, axis=0) if disliked else None

        matches = []
        for jid, s in fused.items():
            job = self._jobs[jid]
            have = {canon_skill(x) for x in job["skills"]}
            matched = sorted(want & have)
            parts = {"retrieval": s / top}
            if rerank:
                parts["skills"] = len(matched) / len(want) if want else 0.0
                if floor:
                    parts["salary"] = min(
                        1.0, max(0.0, (job["max_salary_lpa"] - floor) / floor)
                    )
                if like_c is not None or dislike_c is not None:
                    emb = np.asarray(job["embedding"])
                    aff = (cosine(emb, like_c) if like_c is not None else 0.0) - (
                        cosine(emb, dislike_c) if dislike_c is not None else 0.0
                    )
                    parts["feedback"] = aff
            score = sum(WEIGHTS[p] * v for p, v in parts.items())
            matches.append(Match(job, score, parts, matched))
        matches.sort(key=lambda m: -m.score)
        return matches[:k]


def ndcg(gains: list[int], ideal: list[int], k: int) -> float:
    def dcg(g: list[int]) -> float:
        return sum((2**x - 1) / math.log2(i + 2) for i, x in enumerate(g[:k]))

    best = dcg(sorted(ideal, reverse=True))
    return dcg(gains) / best if best else 0.0
