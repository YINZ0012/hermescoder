"""Persistent memory tool — delegates to MemoryManager."""

from .base import Tool


class MemoryTool(Tool):
    name = "memory"
    description = (
        "Manage persistent curated memory across sessions (MEMORY.md / USER.md). "
        "Actions: add, replace, remove. Targets: memory (agent notes), user (profile). "
        "Save proactively when you learn stable, non-derivable facts. "
        "For multi-step reusable workflows, use save_skill instead."
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["add", "replace", "remove"],
            },
            "target": {
                "type": "string",
                "enum": ["memory", "user"],
            },
            "content": {
                "type": "string",
                "description": "Entry content (required for add/replace)",
            },
            "old_text": {
                "type": "string",
                "description": "Unique substring for replace/remove",
            },
        },
        "required": ["action", "target"],
    }

    _parent_agent = None
    _manager = None

    def execute(
        self,
        action: str,
        target: str,
        content: str = "",
        old_text: str = "",
    ) -> str:
        if self._manager is None:
            return "Error: memory manager not initialized"
        return self._manager.handle_tool_call(
            "memory",
            {
                "action": action,
                "target": target,
                "content": content,
                "old_text": old_text,
            },
        )
