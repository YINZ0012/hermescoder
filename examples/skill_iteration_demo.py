"""Demo: save_skill create → load → update (no API key).

Run from repo root:
    python examples/skill_iteration_demo.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from hermescoder.agent import Agent
from hermescoder.skills import discover_skills
from hermescoder.tools.save_skill import SaveSkillTool
from hermescoder.tools.skill import SkillTool


class FakeLLM:
    model = "fake"

    def chat(self, messages, tools=None, on_token=None):
        class Resp:
            content = "done"
            tool_calls = None
            message = {"role": "assistant", "content": "done"}

        return Resp()


def main():
    tmp = Path(tempfile.mkdtemp(prefix="HERMESCODER-skill-demo-"))
    print(f"=== Demo skills dir: {tmp} ===\n")

    registry = discover_skills(skills_dir=tmp)
    save_tool = SaveSkillTool()
    save_tool._registry = registry
    load_tool = SkillTool()
    load_tool._registry = registry

    created = json.loads(
        save_tool.execute(
            action="create",
            name="code-review",
            description="Five-step code review",
            content="1. Read changed files\n2. Check tests\n3. Note risks\n4. Suggest fixes\n5. Summarize",
        )
    )
    print("[1] save_skill create:")
    print(json.dumps(created, ensure_ascii=False, indent=2))
    print()

    loaded_text = load_tool.execute(name="code-review")
    print("[2] load_skill:")
    print(loaded_text[:200], "...\n")

    updated = json.loads(
        save_tool.execute(
            action="append",
            name="code-review",
            content="6. Confirm CI green before merge",
        )
    )
    print("[3] save_skill append:")
    print(json.dumps(updated, ensure_ascii=False, indent=2))
    print()

    agent = Agent(
        llm=FakeLLM(),
        skills=registry,
        memory_enabled=False,
        skills_dir=str(tmp),
    )
    agent.loaded_skills.add("code-review")
    agent._rebuild_system()
    print("[4] Loaded skill in system prompt:")
    print("CI green" in agent._system, "(append visible after reload)")
    print()

    print("Done. Skills written under:", tmp)


if __name__ == "__main__":
    main()
