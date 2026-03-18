from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Endee Agent Service"
    orchestrator_url: str = "http://localhost:8090"
    orchestrator_retrieve_path: str = "/retrieve"
    endee_url: str = "http://localhost:8080"
    endee_store_path: str = "/api/v1/agent/memory"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_api_key: str | None = None
    max_history_messages: int = 12
    planning_max_steps: int = 3
    retrieval_top_k: int = 5
    enable_memory_writes: bool = True
    request_timeout_seconds: float = 10.0
    important_fact_keywords: tuple[str, ...] = Field(
        default=(
            "remember",
            "preference",
            "deadline",
            "important",
            "always",
            "never",
            "contact",
            "email",
            "phone",
        )
    )

    model_config = SettingsConfigDict(
        env_prefix="AGENT_SERVICE_",
        env_file=".env",
        extra="ignore",
    )


settings = Settings()
