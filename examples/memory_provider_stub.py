"""Example external MemoryProvider — mirrors builtin writes to a sidecar log.

Why MemoryProvider + MemoryManager?
-----------------------------------
- **Provider**: one backend's hooks (sync, prefetch, tools, …)
- **Manager**: registers providers and fans out Agent lifecycle events

Agent never imports your plugin directly; it only holds a MemoryManager.

Run from repo root:
    PYTHONPATH=. python examples/memory_provider_demo.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hermescoder.memory import BuiltinMemoryProvider, MemoryManager, MemoryProvider


class AuditMemoryProvider(MemoryProvider):
    """Minimal external plugin — append-only audit log of memory tool writes."""

    name = "audit"

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.events: list[dict[str, Any]] = []

    def initialize(self, session_id: str = "", **kwargs: Any) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        event = {
            "action": action,
            "target": target,
            "content": content[:200],
            "metadata": metadata or {},
        }
        self.events.append(event)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        skip: bool = False,
    ) -> None:
        if skip:
            return
        # External backends often push to search indexes here — we only log.
        self.events.append({"type": "sync_turn", "session_id": session_id})


# Backward-compatible alias used in README snippets.
EchoMemoryProvider = AuditMemoryProvider
