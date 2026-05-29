"""Hermes-style persistent memory for Hermescoder."""

from .builtin import BuiltinMemoryProvider
from .manager import MemoryManager, build_memory_context_block
from .paths import find_git_root, project_id, resolve_memory_dir
from .project_md import read_project_md_blocks
from .provider import MemoryProvider
from .store import MemoryStore, scan_memory_content

__all__ = [
    "BuiltinMemoryProvider",
    "MemoryManager",
    "MemoryProvider",
    "MemoryStore",
    "build_memory_context_block",
    "find_git_root",
    "project_id",
    "resolve_memory_dir",
    "read_project_md_blocks",
    "scan_memory_content",
]
