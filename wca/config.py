"""Runtime settings, read once from the environment (and .env if present)."""

import os

from dotenv import load_dotenv

load_dotenv()


def _list(name: str, default: str) -> list[str]:
    return [x.strip() for x in os.getenv(name, default).split(",") if x.strip()]


REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://wca:wca@127.0.0.1:5433/wca")

# Ollama native API. 127.0.0.1, not localhost: on Windows "localhost" resolves
# IPv6-first and adds ~1s per call when the server only listens on IPv4.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
# First model is primary; the rest are fallbacks tried in order on failure.
LLM_MODELS = _list("LLM_MODELS", "qwen3:4b-instruct")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "60"))
LLM_NUM_CTX = int(os.getenv("LLM_NUM_CTX", "4096"))

# Short-term memory: recent turns kept verbatim in Redis; older ones get folded
# into a rolling summary once the list reaches 2x this size.
SHORT_TERM_TURNS = int(os.getenv("SHORT_TERM_TURNS", "8"))
EPISODIC_TOP_K = int(os.getenv("EPISODIC_TOP_K", "4"))
EPISODIC_DEDUPE_SIM = float(os.getenv("EPISODIC_DEDUPE_SIM", "0.92"))

# Queue: users are hashed onto N stream shards; one consumer per shard gives
# per-user ordering without cross-worker locks.
QUEUE_SHARDS = int(os.getenv("QUEUE_SHARDS", "2"))
DEBOUNCE_MS = int(os.getenv("DEBOUNCE_MS", "1200"))
MAX_DELIVERIES = int(os.getenv("MAX_DELIVERIES", "3"))
IDEMPOTENCY_TTL_S = int(os.getenv("IDEMPOTENCY_TTL_S", "86400"))

TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "")
TWILIO_FROM = os.getenv("TWILIO_FROM", "")  # e.g. whatsapp:+14155238886 (sandbox)
PUBLIC_WEBHOOK_URL = os.getenv("PUBLIC_WEBHOOK_URL", "")  # used for signature checks
