from __future__ import annotations

from fastapi.testclient import TestClient

from agent_service.agents.llm import BaseLLM
from agent_service.agents.planner import SimplePlanner
from agent_service.agents.service import AgentService
from agent_service.api.dependencies import get_agent_service
from agent_service.api.main import app
from agent_service.config import Settings
from agent_service.memory.extractors import ImportantMemoryExtractor
from agent_service.memory.history import ConversationMemory
from agent_service.models import Message
from agent_service.tools.memory_writer import EndeeMemoryWriterTool
from agent_service.tools.retrieval import OrchestratorRetrievalTool


class StubLLM(BaseLLM):
    async def generate(self, *, system_prompt: str, messages: list[Message]) -> str:
        user_message = next(message.content for message in reversed(messages) if message.role == "user")
        tool_context = next(message.content for message in reversed(messages) if message.role == "tool")
        return f"answer::{user_message}::{tool_context}"


class StubRetrievalTool(OrchestratorRetrievalTool):
    def __init__(self) -> None:
        self.name = "stub_retrieval"

    async def run(self, **kwargs):
        return {
            "results": [
                {
                    "id": "memory-1",
                    "content": "The orchestrator retrieved release notes for Endee.",
                    "score": 0.91,
                    "metadata": {"source": "stub"},
                }
            ]
        }

    @staticmethod
    def format_results(results):
        return "retrieved::The orchestrator retrieved release notes for Endee."


class StubMemoryWriter(EndeeMemoryWriterTool):
    def __init__(self) -> None:
        self.name = "stub_memory_writer"
        self.calls: list[dict[str, object]] = []

    async def run(self, *, session_id: str, memory: str, metadata=None):
        record = {"session_id": session_id, "memory": memory, "metadata": metadata or {}}
        self.calls.append(record)
        return {"stored": True, "record": record}


def build_test_service() -> AgentService:
    test_settings = Settings(enable_memory_writes=True)
    memory_writer = StubMemoryWriter()
    return AgentService(
        planner=SimplePlanner(),
        llm=StubLLM(),
        retrieval_tool=StubRetrievalTool(),
        memory_writer_tool=memory_writer,
        short_term_memory=ConversationMemory(max_messages=6),
        memory_extractor=ImportantMemoryExtractor(test_settings),
    )


def test_agent_query_runs_retrieval_and_store_flow():
    service = build_test_service()
    app.dependency_overrides[get_agent_service] = lambda: service

    client = TestClient(app)
    response = client.post(
        "/agent/query",
        json={
            "session_id": "abc",
            "query": "Remember that my preferred deployment region is us-east-1.",
            "store_important": True,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["session_id"] == "abc"
    assert payload["memory_size"] == 2
    assert payload["tool_calls"][0]["tool_name"] == "stub_retrieval"
    assert payload["tool_calls"][1]["tool_name"] == "stub_memory_writer"
    assert "retrieved::The orchestrator retrieved release notes for Endee." in payload["answer"]

    app.dependency_overrides.clear()


def test_short_term_memory_is_preserved_between_turns():
    service = build_test_service()

    first = client_for(service).post(
        "/agent/query",
        json={"session_id": "session-1", "query": "What did you retrieve?", "store_important": False},
    )
    second = client_for(service).post(
        "/agent/query",
        json={"session_id": "session-1", "query": "And summarize it in one line.", "store_important": False},
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["memory_size"] == 4
    assert len(service._short_term_memory.get("session-1")) == 4


def client_for(service: AgentService) -> TestClient:
    app.dependency_overrides[get_agent_service] = lambda: service
    return TestClient(app)
