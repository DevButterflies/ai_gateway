from __future__ import annotations
 
import hashlib
import json
from collections import Counter
 
import redis.asyncio as aioredis
 
from config import settings
 
 
class LoopDetector:
    """
    Detects when an agent is stuck in a repetitive loop by:
      1. Hashing n-grams of each response and checking for repetition.
      2. Tracking tool-call sequences and detecting identical back-to-back cycles.
    """
 
    WINDOW = 5          # number of recent responses to retain
    NGRAM_N = 4         # n-gram token size
    THRESHOLD = 0.80    # fraction of n-grams that must overlap to call it a loop
 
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
        return f"loop:{agent_id}:{session_id}"
 
    def _ngrams(self, text: str, n: int) -> list[str]:
        tokens = text.lower().split()
        return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
 
    def _hash_ngrams(self, text: str) -> str:
        grams = self._ngrams(text, self.NGRAM_N)
        return hashlib.sha256(json.dumps(sorted(grams)).encode()).hexdigest()
 
    def _jaccard_similarity(self, a: str, b: str) -> float:
        grams_a = set(self._ngrams(a, self.NGRAM_N))
        grams_b = set(self._ngrams(b, self.NGRAM_N))
        if not grams_a and not grams_b:
            return 1.0
        if not grams_a or not grams_b:
            return 0.0
        return len(grams_a & grams_b) / len(grams_a | grams_b)
 
    async def record_response(
        self,
        agent_id: str,
        session_id: str,
        response_text: str,
    ) -> None:
        key = self._key(agent_id, session_id)
        await self._redis.rpush(key, response_text)
        await self._redis.ltrim(key, -self.WINDOW, -1)
        await self._redis.expire(key, 3600)
 
    async def is_looping(
        self,
        agent_id: str,
        session_id: str,
        current_response: str,
    ) -> tuple[bool, str]:
        """
        Returns (is_loop: bool, reason: str).
        Check BEFORE recording the current response.
        """
        key = self._key(agent_id, session_id)
        history_raw = await self._redis.lrange(key, 0, -1)
 
        if len(history_raw) < 2:
            return False, ""
 
        similarities = [
            self._jaccard_similarity(current_response, prev)
            for prev in history_raw[-4:]           # compare against last 4
        ]
 
        max_sim = max(similarities) if similarities else 0.0
        if max_sim >= self.THRESHOLD:
            return True, f"Response similarity {max_sim:.2%} exceeds threshold"
 
        # Check if all recent responses are nearly identical (stuck agent)
        if len(history_raw) >= self.WINDOW:
            all_similar = all(
                self._jaccard_similarity(history_raw[-1], prev) >= self.THRESHOLD
                for prev in history_raw[-self.WINDOW :]
            )
            if all_similar:
                return True, f"Last {self.WINDOW} responses form a repetition cycle"
 
        return False, ""
 
    async def check_tool_cycle(
        self,
        agent_id: str,
        session_id: str,
        tool_name: str,
    ) -> tuple[bool, str]:
        """Detect if the same tool is being called repeatedly with no progress."""
        tool_key = f"toolcycle:{agent_id}:{session_id}"
        await self._redis.rpush(tool_key, tool_name)
        await self._redis.ltrim(tool_key, -6, -1)
        await self._redis.expire(tool_key, 600)
 
        recent_tools = await self._redis.lrange(tool_key, 0, -1)
        if len(recent_tools) >= 4:
            counts = Counter(recent_tools[-4:])
            most_common, count = counts.most_common(1)[0]
            if count >= 3:
                return True, f"Tool '{most_common}' called {count} times in last 4 turns"
 
        return False, ""
 
    async def reset(self, agent_id: str, session_id: str) -> None:
        await self._redis.delete(self._key(agent_id, session_id))
        await self._redis.delete(f"toolcycle:{agent_id}:{session_id}")
 