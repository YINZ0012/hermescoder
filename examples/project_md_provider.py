"""Example: project-level markdown as a standalone MemoryProvider.

BuiltinMemoryProvider already merges CLAUDE.md / AGENTS.md in prefetch when
HERMESCODER_PROJECT_MD=1 (default). This file shows the same idea as an external
provider for homework — e.g. extend to docs/CONTRIBUTING.md only.

Run:
    PYTHONPATH=. python -c "
from pathlib import Path
from examples.project_md_provider import ProjectMdMemoryProvider
p = ProjectMdMemoryProvider()
p.initialize()
print(p.prefetch('any query')[:500] or '(no project md files)')
"
"""

from __future__ import annotations

from typing import Any

from hermescoder.memory import MemoryProvider, read_project_md_blocks


class ProjectMdMemoryProvider(MemoryProvider):
    """Prefetch-only provider — injects repo instruction files."""

    name = "project_md"

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        block = read_project_md_blocks()
        if not block.strip():
            return ""
        return f"# Project instructions\n{block}"

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return []
