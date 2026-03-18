from __future__ import annotations

from typing import Any

import httpx

from agent_service.config import Settings
from agent_service.tools.base import Tool


class EndeeMemoryWriterTool(Tool):
    name = "endee_memory_writer"

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._client = client or httpx.AsyncClient(timeout=settings.request_timeout_seconds)

    async def run(self, *, session_id: str, memory: str, metadata: dict[str, object] | None = None) -> dict[str, Any]:
        if not self._settings.enable_memory_writes:
            return {"stored": False, "reason": "memory writes disabled"}

        payload = {
            "session_id": session_id,
            "memory": memory,
            "metadata": metadata or {},
        }
        url = f"{self._settings.endee_url.rstrip('/')}{self._settings.endee_store_path}"
        try:
            response = await self._client.post(url, json=payload)
            response.raise_for_status()
            return {"stored": True, "destination": "endee", "response": response.json()}
        except httpx.HTTPError as exc:
            return {"stored": False, "destination": "endee", "error": str(exc)}
