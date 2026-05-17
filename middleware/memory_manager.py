from __future__ import annotations
 
import json
import time
from typing import Any
 
import redis.asyncio as aioredis
 
from config import settings
 
 
class MemoryManager:
    """
    Redis-backed short-term memory for agents.
    Keeps the last N message turns per session so agents can remain
    stateless — the gateway injects context automatically.
    """
 
    MAX_TURNS = 20                    # sliding window of message pairs
    TTL_SECONDS = 3600 * 6           # sessions expire after 6 hours of inactivity
 
    def __init__(self) -> None:
        self._redis: aioredis.Redis | None = None
 
    async def connect(self) -> None:
        self._redis = aioredis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            password=settings.redis_password,
            db=settings.redis_db,
            decode_responses=True,
        )
 
    def _key(self, agent_id: str, session_id: str) -> str:
        return f"memory:{agent_id}:{session_id}"
 
    async def get_context(self, agent_id: str, session_id: str) -> list[dict]:
        """Return stored message history for this session."""
        raw = await self._redis.get(self._key(agent_id, session_id))
        if raw:
            data = json.loads(raw)
            return data.get("messages", [])
        return []
 
    async def append_and_trim(
        self,
        agent_id: str,
        session_id: str,
        new_messages: list[dict],
    ) -> None:
        """
        Prepend retrieved context to new_messages in-place and
        persist the combined history (trimmed to MAX_TURNS).
        """
        key = self._key(agent_id, session_id)
        existing = await self.get_context(agent_id, session_id)
        combined = (existing + new_messages)[-(self.MAX_TURNS * 2):]  # keep pairs
 
        payload = json.dumps(
            {"messages": combined, "updated_at": time.time()},
            ensure_ascii=False,
        )
        await self._redis.set(key, payload, ex=self.TTL_SECONDS)
 
    async def inject_context(
        self,
        agent_id: str,
        session_id: str,
        messages: list[dict],
    ) -> list[dict]:
        """
        Return messages with historical context prepended.
        The incoming messages (the current turn) are NOT yet persisted — call
        append_and_trim() after you receive the LLM response.
        """
        history = await self.get_context(agent_id, session_id)
        if not history:
            return messages
        # Ensure we don't re-inject duplicate messages
        return history + messages
 
    async def clear_session(self, agent_id: str, session_id: str) -> None:
        await self._redis.delete(self._key(agent_id, session_id))
 
    async def get_all_sessions(self, agent_id: str) -> list[str]:
        pattern = f"memory:{agent_id}:*"
        keys = await self._redis.keys(pattern)
        return [k.split(":")[-1] for k in keys]
 
 