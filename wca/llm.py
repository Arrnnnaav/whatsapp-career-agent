"""Ollama client: chat with tools, schema-constrained JSON, embeddings.

Failure handling, in order:
  1. Transport errors / timeouts / 5xx  -> exponential backoff on the same model.
  2. Output that fails Pydantic validation -> one repair attempt: the validation
     error is sent back to the model and it is asked to fix its JSON.
  3. Still failing -> next model in LLM_MODELS.
Every call records model, attempts and latency in `stats` so evals can report
retry and fallback rates instead of guessing them.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from wca import config

T = TypeVar("T", bound=BaseModel)

stats: Counter[str] = Counter()


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(
        self,
        models: list[str] | None = None,
        base_url: str | None = None,
        timeout_s: float | None = None,
        retries: int = 2,
    ) -> None:
        self.models = models or config.LLM_MODELS
        self.base_url = (base_url or config.OLLAMA_URL).rstrip("/")
        self.retries = retries
        self._client = httpx.AsyncClient(timeout=timeout_s or config.LLM_TIMEOUT_S)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        delay = 0.5
        for attempt in range(self.retries + 1):
            try:
                r = await self._client.post(f"{self.base_url}{path}", json=payload)
                if r.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        "server error", request=r.request, response=r
                    )
                r.raise_for_status()
                return r.json()
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                stats["transport_retry"] += 1
                if attempt == self.retries or (
                    isinstance(e, httpx.HTTPStatusError)
                    and e.response.status_code < 500
                ):
                    raise LLMError(f"{path} failed: {e}") from e
                await asyncio.sleep(delay)
                delay *= 2
        raise LLMError("unreachable")

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        fmt: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """One chat call. Returns Ollama's `message` dict (content, tool_calls)."""
        last: Exception | None = None
        for m in [model] if model else self.models:
            payload: dict[str, Any] = {
                "model": m,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0, "num_ctx": config.LLM_NUM_CTX},
            }
            if tools:
                payload["tools"] = tools
            if fmt:
                payload["format"] = fmt
            t0 = time.perf_counter()
            try:
                data = await self._post("/api/chat", payload)
            except LLMError as e:
                stats["model_fallback"] += 1
                last = e
                continue
            stats["chat_calls"] += 1
            stats["chat_ms"] += int((time.perf_counter() - t0) * 1000)
            msg = data.get("message") or {}
            msg["_model"] = m
            return msg
        raise LLMError(f"all models failed: {last}")

    async def structured(self, messages: list[dict[str, Any]], schema: type[T]) -> T:
        """Chat constrained to `schema`'s JSON schema, validated, repaired once."""
        json_schema = schema.model_json_schema()
        last: Exception | None = None
        for m in self.models:
            convo = list(messages)
            for attempt in range(2):
                msg = await self.chat(convo, fmt=json_schema, model=m)
                raw = msg.get("content", "")
                try:
                    return schema.model_validate_json(raw)
                except ValidationError as e:
                    last = e
                    stats["json_repair"] += 1
                    convo = convo + [
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": "That JSON failed validation:\n"
                            f"{e}\nReturn corrected JSON only.",
                        },
                    ]
            stats["model_fallback"] += 1
        stats["structured_failed"] += 1
        raise LLMError(f"structured output failed on all models: {last}")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        data = await self._post(
            "/api/embed", {"model": config.EMBED_MODEL, "input": texts}
        )
        stats["embed_calls"] += 1
        return data["embeddings"]


def parse_tool_args(raw: Any) -> dict[str, Any]:
    """Ollama returns tool arguments as a dict, some models as a JSON string."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            v = json.loads(raw)
            return v if isinstance(v, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}
