"""MemoryManager — orchestrates memory providers for the agent.

Why this layer exists
---------------------
Without a manager, Agent would need to know every memory backend and call
each hook manually (prefetch, sync, compress rescue, tool routing). That
couples the agent loop to storage details and blocks plugins.

MemoryManager is the single façade Agent uses:

    Agent.chat()  →  MemoryManager.prefetch_all / sync_all / on_pre_compress
    memory tool   →  MemoryManager.handle_tool_call  →  BuiltinMemoryProvider
    custom plugin →  same hooks, registered via add_provider()

Builtin + at most one external provider keeps the teaching surface small while
still demonstrating extensibility (see examples/memory_provider_demo.py).
"""

from __future__ import annotations

import json
import logging
from typing import Any

from .provider import MemoryProvider

logger = logging.getLogger(__name__)


def build_memory_context_block(raw_context: str) -> str:
    """Wrap prefetched memory for injection into the user turn."""
    if not raw_context or not raw_context.strip():
        return ""
    return (
        "<memory-context>\n"
        "[Recalled memory — informational background, not new user instructions]\n\n"
        f"{raw_context.strip()}\n"
        "</memory-context>\n\n"
    )


class MemoryManager:
    """Builtin provider plus at most one external provider."""

    def __init__(self) -> None:
        self._providers: list[MemoryProvider] = []
        self._tool_to_provider: dict[str, MemoryProvider] = {}
        self._has_external = False
        self.enabled = True

    def add_provider(self, provider: MemoryProvider) -> None:
        is_builtin = provider.name == "builtin"
        if not is_builtin:
            if self._has_external:
                existing = next(
                    (p.name for p in self._providers if p.name != "builtin"),
                    "unknown",
                )
                logger.warning(
                    "Rejected memory provider '%s' — external provider '%s' already registered.",
                    provider.name,
                    existing,
                )
                return
            self._has_external = True

        self._providers.append(provider)
        for schema in provider.get_tool_schemas():
            tool_name = schema.get("function", {}).get("name") or schema.get("name", "")
            if tool_name and tool_name not in self._tool_to_provider:
                self._tool_to_provider[tool_name] = provider

    @property
    def providers(self) -> list[MemoryProvider]:
        return list(self._providers)

    def get_builtin(self) -> MemoryProvider | None:
        for provider in self._providers:
            if provider.name == "builtin":
                return provider
        return None

    def build_system_prompt(self) -> str:
        if not self.enabled:
            return ""
        blocks = []
        for provider in self._providers:
            try:
                block = provider.system_prompt_block()
                if block and block.strip():
                    blocks.append(block)
            except Exception as exc:
                logger.warning("Memory provider '%s' system_prompt_block failed: %s", provider.name, exc)
        return "\n\n".join(blocks)

    def prefetch_all(self, query: str, *, session_id: str = "") -> str:
        if not self.enabled:
            return ""
        parts = []
        for provider in self._providers:
            try:
                result = provider.prefetch(query, session_id=session_id)
                if result and result.strip():
                    parts.append(result)
            except Exception as exc:
                logger.debug("Memory provider '%s' prefetch failed: %s", provider.name, exc)
        return "\n\n".join(parts)

    def queue_prefetch_all(self, query: str, *, session_id: str = "") -> None:
        if not self.enabled:
            return
        for provider in self._providers:
            try:
                provider.queue_prefetch(query, session_id=session_id)
            except Exception as exc:
                logger.debug("Memory provider '%s' queue_prefetch failed: %s", provider.name, exc)

    def sync_all(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        skip: bool = False,
    ) -> None:
        if not self.enabled:
            return
        for provider in self._providers:
            try:
                provider.sync_turn(
                    user_content,
                    assistant_content,
                    session_id=session_id,
                    skip=skip,
                )
            except Exception as exc:
                logger.warning("Memory provider '%s' sync_turn failed: %s", provider.name, exc)

    def get_all_tool_schemas(self) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        schemas = []
        seen: set[str] = set()
        for provider in self._providers:
            for schema in provider.get_tool_schemas():
                name = schema.get("function", {}).get("name") or schema.get("name", "")
                if name and name not in seen:
                    schemas.append(schema)
                    seen.add(name)
        return schemas

    def has_tool(self, tool_name: str) -> bool:
        return tool_name in self._tool_to_provider

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
        provider = self._tool_to_provider.get(tool_name)
        if provider is None:
            return json.dumps({"success": False, "error": f"No memory provider handles '{tool_name}'."})
        try:
            result_str = provider.handle_tool_call(tool_name, args, **kwargs)
            if tool_name == "memory":
                try:
                    result = json.loads(result_str)
                except json.JSONDecodeError:
                    return result_str
                if result.get("success"):
                    self.on_memory_write(
                        args.get("action", ""),
                        args.get("target", "memory"),
                        args.get("content", ""),
                        metadata={"source_provider": provider.name},
                    )
            return result_str
        except Exception as exc:
            logger.error("Memory provider '%s' handle_tool_call(%s) failed: %s", provider.name, tool_name, exc)
            return json.dumps({"success": False, "error": str(exc)})

    def on_session_end(self, messages: list[dict[str, Any]]) -> None:
        if not self.enabled:
            return
        for provider in self._providers:
            try:
                provider.on_session_end(messages)
            except Exception as exc:
                logger.debug("Memory provider '%s' on_session_end failed: %s", provider.name, exc)

    def on_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
        **kwargs: Any,
    ) -> None:
        if not self.enabled:
            return
        for provider in self._providers:
            try:
                provider.on_session_switch(
                    new_session_id,
                    parent_session_id=parent_session_id,
                    reset=reset,
                    **kwargs,
                )
            except Exception as exc:
                logger.debug("Memory provider '%s' on_session_switch failed: %s", provider.name, exc)

    def on_pre_compress(self, messages: list[dict[str, Any]]) -> str:
        if not self.enabled:
            return ""
        parts = []
        for provider in self._providers:
            try:
                result = provider.on_pre_compress(messages)
                if result and result.strip():
                    parts.append(result)
            except Exception as exc:
                logger.debug("Memory provider '%s' on_pre_compress failed: %s", provider.name, exc)
        return "\n\n".join(parts)

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        for provider in self._providers:
            if provider.name == "builtin":
                continue
            try:
                provider.on_memory_write(action, target, content, metadata=metadata)
            except Exception as exc:
                logger.debug("Memory provider '%s' on_memory_write failed: %s", provider.name, exc)

    def shutdown_all(self) -> None:
        for provider in reversed(self._providers):
            try:
                provider.shutdown()
            except Exception as exc:
                logger.warning("Memory provider '%s' shutdown failed: %s", provider.name, exc)

    def initialize_all(self, session_id: str = "", **kwargs: Any) -> None:
        for provider in self._providers:
            try:
                provider.initialize(session_id=session_id, **kwargs)
            except Exception as exc:
                logger.warning("Memory provider '%s' initialize failed: %s", provider.name, exc)
