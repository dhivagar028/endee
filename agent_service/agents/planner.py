from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class PlanStep:
    action: str
    reason: str


class SimplePlanner:
    def plan(self, query: str, should_store_memory: bool, important_memory: str | None) -> list[PlanStep]:
        plan: list[PlanStep] = [
            PlanStep(
                action="retrieve",
                reason="Fetch supporting context from the orchestrator before answering.",
            ),
            PlanStep(
                action="respond",
                reason="Generate the final response with the LLM using memory and retrieved context.",
            ),
        ]
        if should_store_memory and important_memory:
            plan.append(
                PlanStep(
                    action="store_memory",
                    reason="Persist user-important information back into Endee for future sessions.",
                )
            )
        return plan
