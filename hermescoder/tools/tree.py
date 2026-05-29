"""Directory tree view — lightweight alternative to bash tree."""

from pathlib import Path

from .base import Tool

_SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".tox", "dist", "build"}


class TreeTool(Tool):
    name = "tree"
    description = (
        "Show a directory tree (files and folders). "
        "Skips .git, node_modules, __pycache__, venv, etc."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Root directory (default: cwd)",
            },
            "max_depth": {
                "type": "integer",
                "description": "Maximum depth to traverse (default: 3)",
            },
        },
        "required": [],
    }

    def execute(self, path: str = ".", max_depth: int = 3) -> str:
        try:
            root = Path(path).expanduser().resolve()
            if not root.exists():
                return f"Error: {path} not found"
            if not root.is_dir():
                return f"Error: {path} is not a directory"

            depth = max(1, min(int(max_depth), 8))
            lines = [str(root)]
            count = self._walk(root, "", lines, depth, 0)
            header = f"{root} ({count} entries, depth={depth})\n"
            body = "\n".join(lines)
            if len(body) > 8000:
                body = body[:7500] + "\n... (tree truncated)"
            return header + body
        except Exception as e:
            return f"Error: {e}"

    def _walk(self, directory: Path, prefix: str, lines: list[str], max_depth: int, depth: int) -> int:
        if depth >= max_depth:
            return 0

        try:
            entries = sorted(directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError:
            return 0

        visible = [
            e for e in entries
            if e.name not in _SKIP_DIRS and not e.name.startswith(".")
        ]
        count = 0
        for index, entry in enumerate(visible):
            last = index == len(visible) - 1
            branch = "└── " if last else "├── "
            lines.append(f"{prefix}{branch}{entry.name}{'/' if entry.is_dir() else ''}")
            count += 1
            if entry.is_dir():
                extension = "    " if last else "│   "
                count += self._walk(entry, prefix + extension, lines, max_depth, depth + 1)
        return count
