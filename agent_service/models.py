from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class AgentRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    store_important: bool = True


class RetrievalResult(BaseModel):
    id: str | None = None
    content: str
    score: float | None = None
    metadata: dict[str, object] = Field(default_factory=dict)


class ToolCallRecord(BaseModel):
    tool_name: str
    input: dict[str, object]
    output: dict[str, object]


class AgentResponse(BaseModel):
    session_id: str
    answer: str
    plan: list[str]
    tool_calls: list[ToolCallRecord]
    memory_size: int


class RetrieveRequest(BaseModel):
    query: str
    session_id: str
    top_k: int = Field(default=5, ge=1, le=20)
    conversation: list[Message] = Field(default_factory=list)


class RetrieveResponse(BaseModel):
    results: list[RetrievalResult] = Field(default_factory=list)


class StoreMemoryRequest(BaseModel):
    session_id: str
    memory: str
    metadata: dict[str, object] = Field(default_factory=dict)
