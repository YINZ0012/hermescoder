"""Tool registry."""

from .bash import BashTool
from .read import ReadFileTool
from .write import WriteFileTool
from .edit import EditFileTool
from .glob_tool import GlobTool
from .grep import GrepTool
from .tree import TreeTool
from .preview_edit import PreviewEditTool
from .outline import OutlineTool
from .agent import AgentTool
from .skill import SkillTool
from .memory import MemoryTool
from .save_skill import SaveSkillTool

ALL_TOOLS = [
    BashTool(),
    ReadFileTool(),
    WriteFileTool(),
    EditFileTool(),
    PreviewEditTool(),
    GlobTool(),
    GrepTool(),
    TreeTool(),
    OutlineTool(),
    AgentTool(),
    SkillTool(),
    MemoryTool(),
    SaveSkillTool(),
]


def get_tool(name: str):
    """Look up a tool by name."""
    for t in ALL_TOOLS:
        if t.name == name:
            return t
    return None
