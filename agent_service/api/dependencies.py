from __future__ import annotations

from functools import lru_cache

from agent_service.agents.llm import build_llm
from agent_service.agents.planner import SimplePlanner
from agent_service.agents.service import AgentService
from agent_service.config import settings
from agent_service.memory.extractors import ImportantMemoryExtractor
from agent_service.memory.history import ConversationMemory
from agent_service.tools.memory_writer import EndeeMemoryWriterTool
from agent_service.tools.retrieval import OrchestratorRetrievalTool


@lru_cache(maxsize=1)
def get_agent_service() -> AgentService:
    short_term_memory = ConversationMemory(max_messages=settings.max_history_messages)
    return AgentService(
        planner=SimplePlanner(),
        llm=build_llm(settings),
        retrieval_tool=OrchestratorRetrievalTool(settings),
        memory_writer_tool=EndeeMemoryWriterTool(settings),
        short_term_memory=short_term_memory,
        memory_extractor=ImportantMemoryExtractor(settings),
    )
