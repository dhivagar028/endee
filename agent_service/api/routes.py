from __future__ import annotations

from fastapi import APIRouter, Depends

from agent_service.api.dependencies import get_agent_service
from agent_service.agents.service import AgentService
from agent_service.models import AgentRequest, AgentResponse

router = APIRouter()


@router.get("/health")
async def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/agent/query", response_model=AgentResponse)
async def query_agent(request: AgentRequest, service: AgentService = Depends(get_agent_service)) -> AgentResponse:
    return await service.handle(request)
