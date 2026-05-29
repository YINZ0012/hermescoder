"""Memory provider plugin interface.

Why this layer exists
---------------------
Hermescoder memory is not only MEMORY.md on disk. The agent lifecycle touches
memory at many points (session start, prefetch, sync_turn, compression, tools).
MemoryProvider defines those hooks once so multiple backends can plug in:

- **builtin** — file-backed MEMORY.md / USER.md (default)
- **external** — vector DB, team wiki, audit log, etc. (at most one)

Agent and ContextManager talk to MemoryManager, not to a specific store.
New backends implement this ABC instead of forking Agent.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class MemoryProvider(ABC):
    """Hook surface for persistent memory backends."""

    name: str = "provider"

    def initialize(self, session_id: str = "", **kwargs: Any) -> None:
        """Called once when the agent session starts."""

    def system_prompt_block(self) -> str:
        """Static provider info for the system prompt."""
        return ""

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Recall relevant context before a turn."""
        return ""

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        """Optional background prefetch for the next turn."""

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        skip: bool = False,
    ) -> None:
        """Persist insights after a completed turn."""

    def on_session_end(self, messages: list[dict[str, Any]]) -> None:
        """Final extraction when the session ends."""

    def on_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
        **kwargs: Any,
    ) -> None:
        """Session id rotated (/reset, /resume, compression)."""

    def on_pre_compress(self, messages: list[dict[str, Any]]) -> str:
        """Extract insights before messages are discarded. Return text for compressor."""
        return ""

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Mirror built-in memory writes to external backends."""

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """Tool schemas owned by this provider."""
        return []

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
        """Execute a provider-owned tool."""
        raise ValueError(f"Provider '{self.name}' does not handle tool '{tool_name}'")

    def shutdown(self) -> None:
        """Clean shutdown."""
