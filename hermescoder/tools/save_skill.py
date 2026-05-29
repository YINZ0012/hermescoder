"""Persist and iterate skills on disk."""

import json

from .base import Tool


class SaveSkillTool(Tool):
    name = "save_skill"
    description = (
        "Save or update a reusable multi-step procedure as a skill markdown file. "
        "Use for checklists, review workflows, deploy playbooks — NOT for short facts "
        "(use memory tool) or user preferences (use memory target=user). "
        "Actions: create (new file), update (replace body), append (add to body)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["create", "update", "append"],
            },
            "name": {
                "type": "string",
                "description": "Skill name (lowercase, hyphens ok)",
            },
            "description": {
                "type": "string",
                "description": "One-line summary for the skill catalog",
            },
            "content": {
                "type": "string",
                "description": "Markdown body (steps, checklist, procedure)",
            },
            "old_text": {
                "type": "string",
                "description": "Optional substring check before update",
            },
        },
        "required": ["action", "name", "content"],
    }

    _parent_agent = None
    _registry = None

    def execute(
        self,
        action: str,
        name: str,
        content: str,
        description: str = "",
        old_text: str = "",
    ) -> str:
        if self._registry is None:
            return json.dumps({"success": False, "error": "Skill registry not initialized."})

        result = self._registry.save(
            action=action,
            name=name,
            description=description,
            content=content,
            old_text=old_text,
        )
        if result.get("success") and self._parent_agent is not None:
            safe_name = result.get("name", name)
            if safe_name in self._parent_agent.loaded_skills:
                self._parent_agent._rebuild_system()
        return json.dumps(result, ensure_ascii=False)
