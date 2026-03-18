from __future__ import annotations

from typing import Any

import httpx

from agent_service.config import Settings
from agent_service.models import Message, RetrievalResult, RetrieveResponse
from agent_service.tools.base import Tool


class OrchestratorRetrievalTool(Tool):
    name = "orchestrator_retrieval"

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._client = client or httpx.AsyncClient(timeout=settings.request_timeout_seconds)

    async def run(
        self,
        *,
        query: str,
        session_id: str,
        conversation: list[Message],
        top_k: int | None = None,
    ) -> dict[str, Any]:
        payload = {
            "query": query,
            "session_id": session_id,
            "top_k": top_k or self._settings.retrieval_top_k,
            "conversation": [message.model_dump() for message in conversation],
        }
        url = f"{self._settings.orchestrator_url.rstrip('/')}{self._settings.orchestrator_retrieve_path}"
        try:
            response = await self._client.post(url, json=payload)
            response.raise_for_status()
            parsed = RetrieveResponse.model_validate(response.json())
            return {
                "results": [result.model_dump() for result in parsed.results],
                "source": "orchestrator",
            }
        except httpx.HTTPError as exc:
            return {
                "results": [],
                "source": "orchestrator",
                "error": str(exc),
            }

    @staticmethod
    def format_results(results: list[RetrievalResult]) -> str:
        if not results:
            return "No retrieval context available."
        chunks: list[str] = []
        for index, result in enumerate(results, start=1):
            label = result.id or f"doc-{index}"
            score = f" (score={result.score:.3f})" if result.score is not None else ""
            chunks.append(f"[{label}{score}] {result.content}")
        return "\n".join(chunks)
