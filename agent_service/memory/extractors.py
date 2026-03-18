from __future__ import annotations

from agent_service.config import Settings


class ImportantMemoryExtractor:
    def __init__(self, settings: Settings) -> None:
        self._keywords = tuple(keyword.lower() for keyword in settings.important_fact_keywords)

    def extract(self, query: str) -> str | None:
        normalized = query.strip()
        lowered = normalized.lower()
        if not normalized:
            return None
        if any(keyword in lowered for keyword in self._keywords):
            return normalized
        if lowered.startswith("my ") or lowered.startswith("i prefer"):
            return normalized
        return None
