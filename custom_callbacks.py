from __future__ import annotations

import json
import os
import time
from typing import Any

import litellm
from litellm.integrations.custom_logger import CustomLogger

# ---------------------------------------------------------------------------
# Lazy Redis client — imported only when first needed so that LiteLLM can
# load this file even if redis isn't reachable yet at import time.
# ---------------------------------------------------------------------------
_redis_client = None


def _get_redis():
    """Return a shared async Redis client, creating it on first call."""
    global _redis_client
    if _redis_client is None:
        import redis.asyncio as aioredis

        _redis_client = aioredis.Redis(
            host=os.environ.get("REDIS_HOST", "proxy-redis"),   # docker service name
            port=int(os.environ.get("REDIS_PORT", 6379)),
            password=os.environ.get("REDIS_PASSWORD", "password123"),
            db=int(os.environ.get("REDIS_DB", 0)),
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
    return _redis_client


# ---------------------------------------------------------------------------
# Tiny inline helpers (replaces middleware/memory_manager.py and
# middleware/loop_detector.py so no extra files need to be mounted)
# ---------------------------------------------------------------------------

MAX_TURNS   = 20      # sliding window of message pairs kept per session
SESSION_TTL = 21_600  # 6 hours in seconds
LOOP_WINDOW = 5       # last N responses to examine
NGRAM_N     = 4       # n-gram token size for similarity hash


def _ngrams(text: str, n: int) -> set[str]:
    tokens = text.lower().split()
    return {" ".join(tokens[i: i + n]) for i in range(len(tokens) - n + 1)}


def _jaccard(a: str, b: str) -> float:
    ga, gb = _ngrams(a, NGRAM_N), _ngrams(b, NGRAM_N)
    if not ga and not gb:
        return 1.0
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


async def _memory_append(agent_id: str, session_id: str, messages: list[dict]) -> None:
    """Persist the latest messages to Redis, trimmed to MAX_TURNS pairs."""
    r = _get_redis()
    key = f"memory:{agent_id}:{session_id}"
    try:
        raw = await r.get(key)
        existing: list[dict] = json.loads(raw).get("messages", []) if raw else []
        combined = (existing + messages)[-(MAX_TURNS * 2):]
        await r.set(
            key,
            json.dumps({"messages": combined, "updated_at": time.time()}, ensure_ascii=False),
            ex=SESSION_TTL,
        )
    except Exception as exc:
        print(json.dumps({"event": "memory_error", "detail": str(exc)}))


async def _loop_record(agent_id: str, session_id: str, response_text: str) -> None:
    """Append latest response to the loop-detection ring buffer."""
    r = _get_redis()
    key = f"loop:{agent_id}:{session_id}"
    try:
        await r.rpush(key, response_text)
        await r.ltrim(key, -LOOP_WINDOW, -1)
        await r.expire(key, 3600)
    except Exception as exc:
        print(json.dumps({"event": "loop_record_error", "detail": str(exc)}))


async def _loop_check(agent_id: str, session_id: str, current: str) -> tuple[bool, str]:
    """Return (is_looping, reason). Safe — never raises."""
    r = _get_redis()
    key = f"loop:{agent_id}:{session_id}"
    try:
        history = await r.lrange(key, 0, -1)
        if len(history) < 2:
            return False, ""
        sims = [_jaccard(current, prev) for prev in history[-4:]]
        max_sim = max(sims)
        if max_sim >= 0.80:
            return True, f"similarity {max_sim:.0%} exceeds threshold"
    except Exception as exc:
        print(json.dumps({"event": "loop_check_error", "detail": str(exc)}))
    return False, ""


# ---------------------------------------------------------------------------
# The actual LiteLLM callback
# ---------------------------------------------------------------------------

class SmartGatewayCallbackHandler(CustomLogger):
    """
    LiteLLM callback that runs at each stage of the request lifecycle.

    Registered in config.yaml under litellm_settings.callbacks.
    LiteLLM instantiates this once via the dotted string
    'custom_callbacks.SmartGatewayCallbackHandler'.

    All Redis I/O is lazy — the connection is opened on the first actual
    request, not at import time.  This means the container starts cleanly
    even if Redis isn't ready yet.
    """

    def __init__(self) -> None:
        super().__init__()   # required — CustomLogger sets internal state

    # ── pre-call ─────────────────────────────────────────────────────────────

    async def async_pre_call_hook(
        self,
        user_api_key_dict: dict,
        cache: Any,
        data: dict,
        call_type: str,
    ) -> dict | None:
        """Runs immediately before the request is forwarded to the provider."""
        metadata   = data.get("metadata") or {}
        agent_id   = metadata.get("agent_id", "unknown")
        session_id = metadata.get("session_id", "default")

        print(json.dumps({
            "event":      "pre_call",
            "agent_id":   agent_id,
            "session_id": session_id,
            "model":      data.get("model"),
            "n_messages": len(data.get("messages") or []),
        }))
        return data

    # ── success ───────────────────────────────────────────────────────────────

    async def async_log_success_event(
        self,
        kwargs: dict,
        response_obj: Any,
        start_time: float,
        end_time: float,
    ) -> None:
        metadata   = kwargs.get("metadata") or {}
        agent_id   = metadata.get("agent_id", "unknown")
        session_id = metadata.get("session_id", "default")

        response_text = ""
        try:
            response_text = response_obj.choices[0].message.content or ""
        except Exception:
            pass

        # 1. Persist conversation turn to Redis memory
        messages = list(kwargs.get("messages") or [])
        messages.append({"role": "assistant", "content": response_text})
        await _memory_append(agent_id, session_id, messages)

        # 2. Record for loop detection
        await _loop_record(agent_id, session_id, response_text)

        # 3. Structured audit log
        usage = {}
        try:
            usage = dict(response_obj.usage)
        except Exception:
            pass

        print(json.dumps({
            "event":      "success",
            "agent_id":   agent_id,
            "session_id": session_id,
            "model":      kwargs.get("model"),
            "latency_ms": round((end_time - start_time) * 1000, 2),
            "usage":      usage,
            "cost_usd":   kwargs.get("response_cost", 0),
        }))

    # ── failure ───────────────────────────────────────────────────────────────

    async def async_log_failure_event(
        self,
        kwargs: dict,
        response_obj: Any,
        start_time: float,
        end_time: float,
    ) -> None:
        metadata = kwargs.get("metadata") or {}
        print(json.dumps({
            "event":      "failure",
            "agent_id":   metadata.get("agent_id", "unknown"),
            "session_id": metadata.get("session_id", "default"),
            "model":      kwargs.get("model"),
            "error":      str(response_obj),
            "latency_ms": round((end_time - start_time) * 1000, 2),
        }))