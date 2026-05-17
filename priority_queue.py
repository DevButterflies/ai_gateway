from __future__ import annotations
 
import asyncio
import json
import time
from enum import IntEnum
 
import redis.asyncio as aioredis
 
from config import settings
from models import AgentRequest, Priority
 
 
class QueuePriority(IntEnum):
    CRITICAL = 0
    REALTIME = 1
    BATCH = 2
 
 
_PRIORITY_MAP = {
    Priority.CRITICAL: QueuePriority.CRITICAL,
    Priority.REALTIME: QueuePriority.REALTIME,
    Priority.BATCH: QueuePriority.BATCH,
}
 
_QUEUE_KEYS = {
    QueuePriority.CRITICAL: "queue:p0:critical",
    QueuePriority.REALTIME: "queue:p1:realtime",
    QueuePriority.BATCH: "queue:p2:batch",
}
 
 
class TieredPriorityQueue:
    """
    Redis sorted-set backed priority queue.
    Score = unix timestamp — earlier submissions within the same tier
    are served first (FIFO within priority).
    P0 (CRITICAL) is always drained before P1, P1 before P2.
    """
 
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
 
    async def enqueue(self, request: AgentRequest) -> None:
        prio = _PRIORITY_MAP[request.priority]
        key = _QUEUE_KEYS[prio]
        score = time.time()
        payload = request.model_dump_json()
        await self._redis.zadd(key, {payload: score})
 
    async def dequeue(self) -> AgentRequest | None:
        """Pop the highest-priority oldest item."""
        for prio in sorted(QueuePriority):
            key = _QUEUE_KEYS[prio]
            # Atomic pop of the lowest score (earliest timestamp)
            result = await self._redis.zpopmin(key, count=1)
            if result:
                payload, _score = result[0]
                return AgentRequest.model_validate_json(payload)
        return None
 
    async def queue_depth(self) -> dict[str, int]:
        return {
            "critical": await self._redis.zcard(_QUEUE_KEYS[QueuePriority.CRITICAL]),
            "realtime": await self._redis.zcard(_QUEUE_KEYS[QueuePriority.REALTIME]),
            "batch": await self._redis.zcard(_QUEUE_KEYS[QueuePriority.BATCH]),
        }
 