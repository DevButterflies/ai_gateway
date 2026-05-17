from __future__ import annotations
 
import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any
 
import litellm
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
 
from config import settings
from middleware.hitl_interceptor import HITLInterceptor
from middleware.loop_detector import LoopDetector
from middleware.memory_manager import MemoryManager
from middleware.semantic_dispatcher import dispatch_model, score_complexity
from models import AgentRequest, AgentResponse, HITLApproval, Priority
from priority_queue import TieredPriorityQueue
 
 
# ── Application state ─────────────────────────────────────────────────────────
queue         = TieredPriorityQueue()
memory        = MemoryManager()
loop_detector = LoopDetector()
hitl          = HITLInterceptor()
 
 
@asynccontextmanager
async def lifespan(app: FastAPI):
    await queue.connect()
    await memory.connect()
    await loop_detector.connect()
    await hitl.connect()
    worker_task = asyncio.create_task(queue_worker())
    yield
    worker_task.cancel()
 
 
app = FastAPI(title="Smart AI Gateway", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
 
litellm.callbacks = ["custom_callbacks.SmartGatewayCallbackHandler"]
 
 
# ── Routes ────────────────────────────────────────────────────────────────────
 
@app.post("/v1/completions", response_model=AgentResponse)
async def completions(request: AgentRequest) -> AgentResponse:
    t0 = time.time()
 
    # ── Step 1: Priority queue ────────────────────────────────────────────
    if request.priority == Priority.BATCH:
        await queue.enqueue(request)
 
    # ── Step 2: Semantic Dispatcher → pick model/group ────────────────────
    signals      = score_complexity(request.messages, request.tools)
    target_model = dispatch_model(signals, model_hint=request.model_hint)
 
    # ── Step 3: Memory injection ──────────────────────────────────────────
    enriched_messages = await memory.inject_context(
        request.agent_id, request.session_id, request.messages
    )
 
    # ── Step 4: Loop detection ────────────────────────────────────────────
    last_msg = enriched_messages[-1].get("content", "") if enriched_messages else ""
    looping, loop_reason = await loop_detector.is_looping(
        request.agent_id, request.session_id, last_msg
    )
    if looping:
        enriched_messages = _inject_loop_breaker(enriched_messages, loop_reason)
 
    # ── Step 5: Forward to LiteLLM proxy ─────────────────────────────────
    # Tools are passed as-is in OpenAI format.
    # LiteLLM translates them to the correct provider format internally.
    litellm_response = await litellm.acompletion(
        model=target_model,
        messages=enriched_messages,
        tools=request.tools or None,
        metadata={
            "agent_id":         request.agent_id,
            "session_id":       request.session_id,
            "request_id":       request.request_id,
            "complexity_score": signals.score,
        },
        api_base=settings.litellm_proxy_url,
        api_key=settings.litellm_master_key,
    )
 
    response_message = litellm_response.choices[0].message
 
    # LiteLLM always returns tool_calls in OpenAI format regardless of
    # which provider answered — no translation needed on our side.
    raw_tool_calls = [
        tc.model_dump() if hasattr(tc, "model_dump") else dict(tc)
        for tc in (getattr(response_message, "tool_calls", None) or [])
    ]
 
    # ── Step 6: HITL intercept ────────────────────────────────────────────
    hitl_pending    = False
    hitl_request_id = None
 
    if raw_tool_calls:
        intercepted, hitl_id = await hitl.detect_and_intercept(
            request.agent_id, request.session_id, raw_tool_calls
        )
        if intercepted:
            approval = await hitl.wait_for_approval(hitl_id)
            if approval is None or not approval.approved:
                return AgentResponse(
                    request_id=request.request_id,
                    agent_id=request.agent_id,
                    session_id=request.session_id,
                    model_used=target_model,
                    content="[HITL] Awaiting human approval for high-risk tool execution.",
                    tool_calls=raw_tool_calls,
                    tokens_used=0,
                    latency_ms=round((time.time() - t0) * 1000, 2),
                    hitl_pending=True,
                    hitl_request_id=hitl_id,
                )
 
    # ── Step 7: Return ────────────────────────────────────────────────────
    usage = litellm_response.usage or {}
    return AgentResponse(
        request_id=request.request_id,
        agent_id=request.agent_id,
        session_id=request.session_id,
        model_used=litellm_response.model or target_model,
        content=response_message.content or "",
        tool_calls=raw_tool_calls or None,
        tokens_used=getattr(usage, "total_tokens", 0),
        latency_ms=round((time.time() - t0) * 1000, 2),
        hitl_pending=hitl_pending,
        hitl_request_id=hitl_request_id,
    )
 
 
@app.post("/v1/approve/{request_id}", summary="HITL approval webhook")
async def approve_tool_call(request_id: str, approval: HITLApproval) -> dict:
    approval.request_id = request_id
    success = await hitl.record_approval(approval)
    if not success:
        raise HTTPException(status_code=404, detail="HITL request not found or expired")
    return {"status": "approved" if approval.approved else "denied", "request_id": request_id}
 
 
@app.get("/v1/hitl/pending", summary="List pending HITL approvals")
async def list_pending_hitl() -> list[dict]:
    return await hitl.list_pending()
 
 
@app.get("/v1/queue/depth", summary="Priority queue depths")
async def queue_depth_endpoint() -> dict:
    return await queue.queue_depth()
 
 
@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "version": "2.0.0"}
 
 
# ── Helpers ───────────────────────────────────────────────────────────────────
 
def _inject_loop_breaker(messages: list[dict], reason: str) -> list[dict]:
    breaker = {
        "role": "system",
        "content": (
            f"[GATEWAY GUARDRAIL] Loop detected: {reason}. "
            "You must approach this differently. Do NOT repeat your previous response. "
            "Summarize what you have tried so far and try a completely different approach, "
            "or explicitly state that you cannot proceed."
        ),
    }
    if messages and messages[0]["role"] == "system":
        return [messages[0], breaker] + messages[1:]
    return [breaker] + messages
 
 
async def queue_worker() -> None:
    while True:
        req = await queue.dequeue()
        if req:
            try:
                await completions(req)
            except Exception as exc:
                print(f"[queue_worker] error processing {req.request_id}: {exc}")
        else:
            await asyncio.sleep(settings.queue_poll_interval_ms / 1000)