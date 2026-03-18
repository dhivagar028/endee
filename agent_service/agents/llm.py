from __future__ import annotations

from abc import ABC, abstractmethod

import httpx

from agent_service.config import Settings
from agent_service.models import Message


class BaseLLM(ABC):
    @abstractmethod
    async def generate(self, *, system_prompt: str, messages: list[Message]) -> str:
        raise NotImplementedError


class OpenAICompatibleLLM(BaseLLM):
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._client = client or httpx.AsyncClient(timeout=settings.request_timeout_seconds)

    async def generate(self, *, system_prompt: str, messages: list[Message]) -> str:
        if not self._settings.openai_api_key:
            raise RuntimeError("Missing OpenAI API key")

        payload = {
            "model": self._settings.openai_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                *[message.model_dump() for message in messages],
            ],
        }
        response = await self._client.post(
            f"{self._settings.openai_base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {self._settings.openai_api_key}"},
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


class HeuristicLLM(BaseLLM):
    async def generate(self, *, system_prompt: str, messages: list[Message]) -> str:
        user_message = next((message.content for message in reversed(messages) if message.role == "user"), "")
        context_message = next((message.content for message in reversed(messages) if message.role == "tool"), "")
        prefix = "I used the retrieved context to answer your question." if context_message else "I answered using the current conversation context."
        return f"{prefix}\n\nQuestion: {user_message}\n\nContext:\n{context_message or 'No external context was needed.'}"


def build_llm(settings: Settings) -> BaseLLM:
    if settings.openai_api_key:
        return OpenAICompatibleLLM(settings)
    return HeuristicLLM()
