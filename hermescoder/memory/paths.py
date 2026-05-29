"""Memory directory resolution — project-scoped like Claude Code memdir."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path

_SAFE_PROJECT_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_project_id(name: str) -> str:
    cleaned = _SAFE_PROJECT_RE.sub("-", name.strip()).strip(".-_")
    return cleaned or "default"


def find_git_root(start: Path | None = None) -> Path | None:
    """Return the git repository root, or None if not in a git repo."""
    cur = (start or Path.cwd()).resolve()
    for directory in [cur, *cur.parents]:
        if (directory / ".git").exists():
            return directory
    return None


def project_id(start: Path | None = None) -> str:
    """Stable project identifier for memory storage."""
    git_root = find_git_root(start)
    if git_root is not None:
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=git_root,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                git_root = Path(result.stdout.strip()).resolve()
        except (OSError, subprocess.SubprocessError):
            pass
        return _sanitize_project_id(str(git_root).lower())

    cwd = (start or Path.cwd()).resolve()
    digest = hashlib.sha256(str(cwd).encode()).hexdigest()[:12]
    return f"cwd-{digest}"


def resolve_memory_dir(override: str | Path | None = None, start: Path | None = None) -> Path:
    """Resolve the memories directory for the current project."""
    if override:
        path = Path(os.path.expanduser(str(override))).resolve()
        return path

    env_override = os.getenv("HERMESCODER_MEMORY_DIR")
    if env_override:
        return Path(os.path.expanduser(env_override)).resolve()

    pid = project_id(start)
    return Path.home() / ".hermescoder" / "projects" / pid / "memories"
