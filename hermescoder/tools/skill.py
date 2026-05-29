"""Skill loading tool (inspired by Claude Code's skill system).

Skills are declarative .md files discovered at startup. The agent loads
them on demand when a task matches an available skill.
"""

from .base import Tool


class SkillTool(Tool):
    name = "load_skill"
    description = (
        "Load a skill's full instructions by name. "
        "Call this when a task matches an available skill listed in the system prompt. "
        "To persist a new or updated workflow after a task, use save_skill."
    )
    parameters = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Skill name (from Available Skills list)",
            },
        },
        "required": ["name"],
    }

    # set by Agent.__init__ after construction
    _parent_agent = None
    _registry = None

    def execute(self, name: str) -> str:
        if self._registry is None:
            return "Error: skill registry not initialized"

        skill = self._registry.get(name)
        if skill is None:
            available = ", ".join(self._registry.names()) or "(none)"
            return f"Error: skill '{name}' not found. Available: {available}"

        if self._parent_agent is not None:
            self._parent_agent.loaded_skills.add(name)
            self._parent_agent._rebuild_system()

        return f"# Skill: {skill.name}\n\n{skill.body}"
