"""Read project-level instruction files (CLAUDE.md, AGENTS.md) for prefetch."""

from __future__ import annotations

import os
from pathlib import Path

from .paths import find_git_root

_PROJECT_MD_FILES = ("CLAUDE.md", "AGENTS.md")


def read_project_md_blocks(
    start: Path | None = None,
    *,
    max_chars_per_file: int = 4000,
) -> str:
    """Return concatenated project markdown blocks, or empty string if none found."""
    root = find_git_root(start) or (start or Path.cwd()).resolve()
    parts: list[str] = []
    for name in _PROJECT_MD_FILES:
        path = root / name
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not text:
            continue
        if len(text) > max_chars_per_file:
            text = text[:max_chars_per_file] + "\n...(truncated)"
        parts.append(f"# {name}\n{text}")
    return "\n\n".join(parts)


def project_md_enabled() -> bool:
    """True unless HERMESCODER_PROJECT_MD is disabled."""
    return os.getenv("HERMESCODER_PROJECT_MD", "1") not in ("0", "false", "False")
