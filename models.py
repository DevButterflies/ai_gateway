from __future__ import annotations
 
import uuid
from enum import Enum
from typing import Any
 
from pydantic import BaseModel, Field
 
 
class Priority(str, Enum):
    CRITICAL = "critical"   # P0 — system orchestrators
    REALTIME = "realtime"   # P1 — customer-facing agents
    BATCH = "batch"         # P2 — research / background
 
 
class AgentRequest(BaseModel):
    agent_id: str
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    priority: Priority = Priority.BATCH
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None      # universal tool schema
    model_hint: str | None = None                  # caller preference (overridable)
    metadata: dict[str, Any] = Field(default_factory=dict)
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
 
 
class AgentResponse(BaseModel):
    request_id: str
    agent_id: str
    session_id: str
    model_used: str
    content: str
    tool_calls: list[dict[str, Any]] | None = None
    tokens_used: int
    latency_ms: float
    from_cache: bool = False
    hitl_pending: bool = False
    hitl_request_id: str | None = None
 
 
class HITLApproval(BaseModel):
    request_id: str
    approved: bool
    approver_id: str
    reason: str | None = None
 