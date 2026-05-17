from __future__ import annotations
 
import asyncio
import json
import time
import uuid
 
import redis.asyncio as aioredis
 
from config import settings
from models import HITLApproval
 
 
class HITLInterceptor:
    """
    Human-in-the-Loop gate for high-risk tool calls.
 
    Flow:
      1. detect_and_intercept() identifies risky tools in a pending request.
      2. If found, the request is stored in Redis and an asyncio.Event is
         created. The calling coroutine blocks on this event (up to timeout).
      3. An external HITL webhook (POST /approve/{request_id}) calls
         record_approval() which fires the event.
      4. The blocked coroutine resumes and either continues or aborts.
    """
 
    _PENDING_PREFIX = "hitl:pending:"
    _APPROVAL_PREFIX = "hitl:approved:"
 
    def __init__(self) -> None:
        self._redis: aioredis.Redis | None = None
        self._events: dict[str, asyncio.Event] = {}
 
    async def connect(self) -> None:
        self._redis = aioredis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            password=settings.redis_password,
            db=settings.redis_db,
            decode_responses=True,
        )
 
    def _is_high_risk(self, tool_call: dict) -> bool:
        name = tool_call.get("name", "")
        return name in settings.hitl_high_risk_tools
 
    async def detect_and_intercept(
        self,
        agent_id: str,
        session_id: str,
        proposed_tool_calls: list[dict],
    ) -> tuple[bool, str | None]:
        """
        Inspect proposed tool calls. If any are high-risk, pause execution.
 
        Returns:
            (intercepted: bool, hitl_request_id: str | None)
        """
        risky = [tc for tc in proposed_tool_calls if self._is_high_risk(tc)]
        if not risky:
            return False, None
 
        request_id = str(uuid.uuid4())
        payload = json.dumps(
            {
                "request_id": request_id,
                "agent_id": agent_id,
                "session_id": session_id,
                "risky_tools": risky,
                "created_at": time.time(),
            }
        )
        await self._redis.set(
            f"{self._PENDING_PREFIX}{request_id}",
            payload,
            ex=settings.hitl_timeout_seconds + 60,
        )
        return True, request_id
 
    async def wait_for_approval(self, request_id: str) -> HITLApproval | None:
        """
        Block until an approval arrives or the timeout elapses.
        Returns None on timeout (treat as implicit denial).
        """
        event = asyncio.Event()
        self._events[request_id] = event
 
        try:
            await asyncio.wait_for(
                event.wait(),
                timeout=settings.hitl_timeout_seconds,
            )
        except asyncio.TimeoutError:
            self._events.pop(request_id, None)
            await self._redis.delete(f"{self._PENDING_PREFIX}{request_id}")
            return None
 
        raw = await self._redis.get(f"{self._APPROVAL_PREFIX}{request_id}")
        if raw:
            return HITLApproval(**json.loads(raw))
        return None
 
    async def record_approval(self, approval: HITLApproval) -> bool:
        """Called by the /approve webhook. Fires the waiting coroutine."""
        pending_raw = await self._redis.get(
            f"{self._PENDING_PREFIX}{approval.request_id}"
        )
        if not pending_raw:
            return False  # request not found or already expired
 
        await self._redis.set(
            f"{self._APPROVAL_PREFIX}{approval.request_id}",
            approval.model_dump_json(),
            ex=300,
        )
        await self._redis.delete(f"{self._PENDING_PREFIX}{approval.request_id}")
 
        event = self._events.pop(approval.request_id, None)
        if event:
            event.set()
        return True
 
    async def list_pending(self) -> list[dict]:
        keys = await self._redis.keys(f"{self._PENDING_PREFIX}*")
        result = []
        for k in keys:
            raw = await self._redis.get(k)
            if raw:
                result.append(json.loads(raw))
        return result
 