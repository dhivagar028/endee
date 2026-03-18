from __future__ import annotations

from agent_service.agents.llm import BaseLLM
from agent_service.agents.planner import PlanStep, SimplePlanner
from agent_service.memory.extractors import ImportantMemoryExtractor
from agent_service.memory.history import ConversationMemory
from agent_service.models import AgentRequest, AgentResponse, Message, RetrievalResult, ToolCallRecord
from agent_service.tools.memory_writer import EndeeMemoryWriterTool
from agent_service.tools.retrieval import OrchestratorRetrievalTool

SYSTEM_PROMPT = """You are an Endee-backed agent. Use retrieved context when available, preserve short-term conversational context, and answer clearly. If context is missing or weak, say so briefly and continue helpfully."""


class AgentService:
    def __init__(
        self,
        *,
        planner: SimplePlanner,
        llm: BaseLLM,
        retrieval_tool: OrchestratorRetrievalTool,
        memory_writer_tool: EndeeMemoryWriterTool,
        short_term_memory: ConversationMemory,
        memory_extractor: ImportantMemoryExtractor,
    ) -> None:
        self._planner = planner
        self._llm = llm
        self._retrieval_tool = retrieval_tool
        self._memory_writer_tool = memory_writer_tool
        self._short_term_memory = short_term_memory
        self._memory_extractor = memory_extractor

    async def handle(self, request: AgentRequest) -> AgentResponse:
        history = self._short_term_memory.get(request.session_id)
        current_user_message = Message(role="user", content=request.query)
        conversation = [*history, current_user_message]
        important_memory = self._memory_extractor.extract(request.query)
        plan = self._planner.plan(request.query, request.store_important, important_memory)

        tool_calls: list[ToolCallRecord] = []
        retrieved_results: list[RetrievalResult] = []
        tool_context = ""

        for step in plan:
            if step.action == "retrieve":
                tool_output = await self._retrieval_tool.run(
                    query=request.query,
                    session_id=request.session_id,
                    conversation=conversation,
                )
                retrieved_results = [RetrievalResult.model_validate(item) for item in tool_output.get("results", [])]
                tool_context = self._retrieval_tool.format_results(retrieved_results)
                tool_calls.append(
                    ToolCallRecord(
                        tool_name=self._retrieval_tool.name,
                        input={"query": request.query, "session_id": request.session_id},
                        output=tool_output,
                    )
                )
            elif step.action == "store_memory" and important_memory:
                tool_output = await self._memory_writer_tool.run(
                    session_id=request.session_id,
                    memory=important_memory,
                    metadata={"source": "agent_service", "query": request.query},
                )
                tool_calls.append(
                    ToolCallRecord(
                        tool_name=self._memory_writer_tool.name,
                        input={"session_id": request.session_id, "memory": important_memory},
                        output=tool_output,
                    )
                )

        llm_messages = [
            *conversation,
            Message(role="tool", content=tool_context),
        ]
        answer = await self._llm.generate(system_prompt=SYSTEM_PROMPT, messages=llm_messages)

        self._short_term_memory.extend(
            request.session_id,
            [current_user_message, Message(role="assistant", content=answer)],
        )

        return AgentResponse(
            session_id=request.session_id,
            answer=answer,
            plan=[self._format_plan_step(step) for step in plan],
            tool_calls=tool_calls,
            memory_size=self._short_term_memory.size(request.session_id),
        )

    @staticmethod
    def _format_plan_step(step: PlanStep) -> str:
        return f"{step.action}: {step.reason}"
