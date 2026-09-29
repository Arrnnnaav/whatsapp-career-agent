"""Synthetic but structured job catalog (deterministic, seeded).

Titles, skills and descriptions deliberately use different vocabulary for the
same thing ("Server-Side Developer" vs "Backend Engineer", "k8s" vs
"Kubernetes"), so lexical and semantic retrieval fail in different places.
`family` is ground truth for evals only; retrieval never reads it.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

CITIES = ["Bangalore", "Gurgaon", "Pune", "Hyderabad", "Mumbai", "Noida", "Chennai"]
TAGS = [
    "startup", "mnc", "night shifts", "travel", "contract", "service bond",
    "weekend work", "fintech", "edtech", "healthtech", "ecommerce", "saas",
]  # fmt: skip

FAMILIES: dict[str, dict] = {
    "backend": {
        "titles": ["Backend Engineer", "Server-Side Developer", "API Engineer",
                   "Software Engineer, Platform", "Python Developer", "Go Developer"],
        "skills": ["python", "django", "fastapi", "java", "go", "postgresql", "redis",
                   "kafka", "microservices", "rest apis", "docker", "aws"],
        "blurbs": ["design and scale the services and APIs behind our product",
                   "own server-side systems: data models, queues and service reliability",
                   "build high-throughput services that other teams depend on"],
        "base": 10,
    },
    "frontend": {
        "titles": ["Frontend Engineer", "UI Developer", "React Developer", "Web Engineer"],
        "skills": ["react", "typescript", "javascript", "next.js", "css", "redux", "html", "vue"],
        "blurbs": ["craft fast, accessible interfaces used by millions",
                   "turn designs into polished, responsive web experiences",
                   "own our design system and client-side performance"],
        "base": 9,
    },
    "ml": {
        "titles": ["Machine Learning Engineer", "AI Engineer", "Applied Scientist",
                   "LLM Engineer", "ML Platform Engineer"],
        "skills": ["python", "pytorch", "tensorflow", "llms", "nlp", "computer vision",
                   "mlops", "transformers", "rag", "vector databases"],
        "blurbs": ["train and ship models that power recommendations and search",
                   "put language models into production and measure them",
                   "build retrieval and generation pipelines on top of foundation models"],
        "base": 14,
    },
    "data_science": {
        "titles": ["Data Scientist", "Decision Scientist", "Analytics Scientist"],
        "skills": ["python", "statistics", "sql", "machine learning", "a/b testing",
                   "pandas", "scikit-learn"],
        "blurbs": ["run experiments and build models that shape product decisions",
                   "find signal in messy behavioural data and explain it",
                   "own forecasting and causal analysis for the business"],
        "base": 12,
    },
    "data_eng": {
        "titles": ["Data Engineer", "Big Data Engineer", "ETL Developer", "Analytics Engineer"],
        "skills": ["spark", "airflow", "sql", "kafka", "dbt", "snowflake", "python", "hadoop"],
        "blurbs": ["build the pipelines and warehouse everyone else queries",
                   "move terabytes reliably from sources to analytics tables",
                   "own batch and streaming data infrastructure"],
        "base": 11,
    },
    "devops": {
        "titles": ["DevOps Engineer", "Site Reliability Engineer", "Platform Engineer",
                   "Cloud Engineer"],
        "skills": ["kubernetes", "docker", "terraform", "aws", "ci/cd", "linux",
                   "prometheus", "gcp"],
        "blurbs": ["keep production up: deploys, observability and incident response",
                   "automate infrastructure and developer tooling",
                   "run our clusters and make releases boring"],
        "base": 11,
    },
    "mobile": {
        "titles": ["Android Developer", "iOS Developer", "Mobile Engineer", "Flutter Developer"],
        "skills": ["kotlin", "swift", "flutter", "android", "ios", "react native"],
        "blurbs": ["build the app our customers open every day",
                   "ship smooth, offline-friendly mobile experiences",
                   "own app performance and release quality"],
        "base": 9,
    },
    "qa": {
        "titles": ["QA Engineer", "SDET", "Test Automation Engineer"],
        "skills": ["selenium", "pytest", "cypress", "test automation", "api testing", "java"],
        "blurbs": ["build the test suites that let us release daily",
                   "find bugs before customers do and automate the checks",
                   "own quality gates across web and API surfaces"],
        "base": 7,
    },
    "product": {
        "titles": ["Product Manager", "Associate Product Manager", "Product Owner"],
        "skills": ["roadmapping", "user research", "sql", "analytics",
                   "stakeholder management", "jira"],
        "blurbs": ["decide what we build next and why",
                   "talk to users, define problems and drive delivery with engineering",
                   "own a product area end to end, from discovery to metrics"],
        "base": 14,
    },
    "analyst": {
        "titles": ["Data Analyst", "Business Analyst", "BI Analyst"],
        "skills": ["sql", "excel", "tableau", "power bi", "python", "dashboards"],
        "blurbs": ["answer business questions with data and clear dashboards",
                   "own reporting for sales and operations teams",
                   "turn raw tables into decisions leadership trusts"],
        "base": 6,
    },
}  # fmt: skip

# How skills are sometimes written in job text (canonical -> alias).
TEXT_ALIASES = {
    "kubernetes": "k8s", "postgresql": "Postgres", "go": "Golang", "javascript": "JS",
    "machine learning": "ML", "llms": "large language models", "ci/cd": "CI/CD pipelines",
}  # fmt: skip

COMPANIES = [
    "Zentra", "Quillpay", "Norhaven", "Brightlane", "Kavach Labs", "Tessellate",
    "Orbitly", "Mintwise", "Parallax Health", "Shoonya", "Vertexa", "Lumio",
    "Crestline", "Asterix Tech", "Dhruva Systems", "Pixelfarm", "Ruptor", "Yantra AI",
]  # fmt: skip


@dataclass
class Job:
    id: int
    title: str
    company: str
    city: str
    work_mode: str
    min_salary_lpa: float
    max_salary_lpa: float
    exp_min: int
    exp_max: int
    skills: list[str]
    tags: list[str]
    description: str
    family: str
    embedding: list[float] | None = field(default=None, repr=False)


def generate(n: int = 1200, seed: int = 42) -> list[Job]:
    rng = random.Random(seed)
    jobs: list[Job] = []
    fams = list(FAMILIES)
    for i in range(1, n + 1):
        fam = fams[(i - 1) % len(fams)]
        spec = FAMILIES[fam]
        title = rng.choice(spec["titles"])
        exp_min = rng.choice([0, 0, 1, 2, 3, 4, 5, 6, 8])
        exp_max = exp_min + rng.choice([2, 3, 4])
        seniority = "Senior " if exp_min >= 5 and rng.random() < 0.6 else ""
        mode = rng.choices(["onsite", "hybrid", "remote"], weights=[4, 4, 2])[0]
        city = rng.choice(CITIES)
        lo = round(
            spec["base"] + exp_min * rng.uniform(2.0, 3.5) + rng.uniform(-2, 3), 1
        )
        hi = round(lo * rng.uniform(1.3, 1.7), 1)
        skills = rng.sample(spec["skills"], k=rng.randint(3, 5))
        tags = rng.sample(TAGS, k=rng.randint(1, 3))
        company = rng.choice(COMPANIES)
        shown = [TEXT_ALIASES.get(s, s) if rng.random() < 0.5 else s for s in skills]
        desc = (
            f"{company} is hiring a {seniority}{title} in {city} ({mode}). "
            f"You will {rng.choice(spec['blurbs'])}. "
            f"We look for {exp_min}-{exp_max} years of experience with {', '.join(shown)}. "
            f"Compensation {lo}-{hi} LPA. About us: {', '.join(tags)}."
        )
        jobs.append(
            Job(i, f"{seniority}{title}", company, city, mode, lo, hi, exp_min, exp_max,
                skills, tags, desc, fam)
        )  # fmt: skip
    return jobs


def embed_text(j: Job) -> str:
    return f"{j.title}. {j.description}"


async def seed(pool, llm, n: int = 1200, batch: int = 64) -> int:
    """(Re)load the catalog with embeddings. Idempotent on job id."""
    jobs = generate(n)
    for start in range(0, len(jobs), batch):
        chunk = jobs[start : start + batch]
        vecs = await llm.embed([embed_text(j) for j in chunk])
        async with pool.connection() as c:
            async with c.cursor() as cur:
                await cur.executemany(
                    "INSERT INTO jobs (id, title, company, city, work_mode, min_salary_lpa, "
                    "max_salary_lpa, exp_min, exp_max, skills, tags, description, family, embedding) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector) "
                    "ON CONFLICT (id) DO UPDATE SET embedding = EXCLUDED.embedding, "
                    "description = EXCLUDED.description, title = EXCLUDED.title",
                    [
                        (j.id, j.title, j.company, j.city, j.work_mode, j.min_salary_lpa,
                         j.max_salary_lpa, j.exp_min, j.exp_max, j.skills, j.tags,
                         j.description, j.family, v)
                        for j, v in zip(chunk, vecs)
                    ],
                )  # fmt: skip
    return len(jobs)
