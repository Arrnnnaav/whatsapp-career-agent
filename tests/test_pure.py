import httpx
import pytest
from pydantic import BaseModel

from wca.channels import twilio_signature
from wca.jobs import generate
from wca.llm import LLM, parse_tool_args
from wca.matching import filter_sql, ndcg, rrf, tokenize, violates
from wca.memory import normalize


def test_rrf_rewards_agreement():
    s = rrf([[1, 2, 3], [2, 1, 4]])
    assert s[1] == s[2] > s[3]
    assert s[3] == s[4]


def test_tokenize_maps_aliases():
    assert tokenize("Golang and k8s, Postgres") == [
        "go",
        "and",
        "kubernetes",
        "postgresql",
    ]


def test_ndcg_perfect_and_empty():
    assert ndcg([2, 1, 0], [2, 1, 0], 3) == 1.0
    assert ndcg([0, 0], [0, 0], 2) == 0.0
    assert ndcg([0, 2], [2, 0], 2) < 1.0


def test_filter_sql_and_violates_agree():
    profile = {"city": "Pune", "min_salary_lpa": "20", "experience_years": "3",
               "dealbreakers": ["night shifts"], "work_mode": "hybrid"}  # fmt: skip
    where, params = filter_sql(profile)
    assert "city = %s" in where and params[0] == "Pune"
    job = {"city": "Pune", "work_mode": "onsite", "max_salary_lpa": 25, "exp_min": 2,
           "exp_max": 5, "tags": ["saas"]}  # fmt: skip
    assert not violates(job, profile)
    assert violates({**job, "city": "Mumbai"}, profile)
    assert not violates({**job, "city": "Mumbai", "work_mode": "remote"}, profile)
    assert violates({**job, "max_salary_lpa": 15}, profile)
    assert violates({**job, "tags": ["night shifts"]}, profile)
    assert violates({**job, "exp_min": 4}, profile)


def test_remote_only_profile():
    job = {"city": "Pune", "work_mode": "hybrid", "max_salary_lpa": 25, "exp_min": 0,
           "exp_max": 9, "tags": []}  # fmt: skip
    assert violates(job, {"work_mode": "remote"})
    assert (
        filter_sql({"work_mode": "remote", "city": "Pune"})[0] == "work_mode = 'remote'"
    )


@pytest.mark.parametrize(
    "key,raw,want",
    [("min_salary_lpa", "25 lakh", "25"), ("min_salary_lpa", "18.5L", "18.5"),
     ("min_salary_lpa", "a lot", None), ("work_mode", "WFH", "remote"),
     ("work_mode", "on-site", "onsite"), ("work_mode", "sometimes", None),
     ("city", "pune", "Pune"), ("skills", "Python", "python"),
     ("experience_years", "about 3 yrs", "3")],
)  # fmt: skip
def test_normalize(key, raw, want):
    assert normalize(key, raw) == want


def test_generate_is_deterministic():
    a, b = generate(50), generate(50)
    assert [j.description for j in a] == [j.description for j in b]
    assert all(j.max_salary_lpa > j.min_salary_lpa for j in a)


def test_twilio_signature_known_vector():
    # Example from Twilio's webhook security docs.
    params = {"CallSid": "CA1234567890ABCDE", "Caller": "+12349013030", "Digits": "1234",
              "From": "+12349013030", "To": "+18005551212"}  # fmt: skip
    sig = twilio_signature(
        "12345", "https://mycompany.com/myapp.php?foo=1&bar=2", params
    )
    assert sig == "0/KCTR6DLpKmkAf8muzZqo1nDgQ="


def test_parse_tool_args():
    assert parse_tool_args({"a": 1}) == {"a": 1}
    assert parse_tool_args('{"a": 1}') == {"a": 1}
    assert parse_tool_args("not json") == {}


class _Out(BaseModel):
    city: str


async def test_structured_repairs_invalid_json_once():
    replies = iter(['{"town": "Pune"}', '{"city": "Pune"}'])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": next(replies)}})

    llm = LLM(models=["m1"], base_url="http://x")
    llm._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    out = await llm.structured([{"role": "user", "content": "?"}], _Out)
    assert out.city == "Pune"


async def test_chat_falls_back_to_next_model_on_server_error():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        model = json.loads(request.content)["model"]
        seen.append(model)
        if model == "bad":
            return httpx.Response(503)
        return httpx.Response(200, json={"message": {"content": "ok"}})

    llm = LLM(models=["bad", "good"], base_url="http://x", retries=0)
    llm._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    msg = await llm.chat([{"role": "user", "content": "hi"}])
    assert msg["content"] == "ok" and msg["_model"] == "good"
    assert seen == ["bad", "good"]


def test_unbacked_claims_detects_narrated_actions():
    from wca.agent import unbacked_claims

    assert unbacked_claims("Job 12 marked as liked!", []) == ["save_feedback"]
    assert unbacked_claims("Job 12 marked as liked!", ["save_feedback"]) == []
    assert unbacked_claims("Let me find some roles for you", []) == ["search_jobs"]
    assert unbacked_claims("Pune it is. Anything else?", []) == []


def test_cited_job_ids():
    from wca.agent import JOB_TAG, cited_job_ids

    assert cited_job_ids("[Job 1] Backend at X; also job #45 and Job 7") == {1, 45, 7}
    assert JOB_TAG.findall("1. [job 812] Backend Engineer") == ["812"]
