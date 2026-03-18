from __future__ import annotations

from collections import defaultdict, deque
from threading import Lock

from agent_service.models import Message


class ConversationMemory:
    def __init__(self, max_messages: int = 12) -> None:
        self._max_messages = max_messages
        self._store: dict[str, deque[Message]] = defaultdict(lambda: deque(maxlen=max_messages))
        self._lock = Lock()

    def append(self, session_id: str, message: Message) -> None:
        with self._lock:
            self._store[session_id].append(message)

    def extend(self, session_id: str, messages: list[Message]) -> None:
        with self._lock:
            history = self._store[session_id]
            for message in messages:
                history.append(message)

    def get(self, session_id: str) -> list[Message]:
        with self._lock:
            return list(self._store[session_id])

    def size(self, session_id: str) -> int:
        with self._lock:
            return len(self._store[session_id])
