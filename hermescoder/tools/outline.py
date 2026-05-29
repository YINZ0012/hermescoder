"""Python code structure outline via AST."""

import ast
from pathlib import Path

from .grep import _SKIP_DIRS
from .base import Tool


class OutlineTool(Tool):
    name = "outline"
    description = (
        "List top-level functions and classes in Python files (line numbers). "
        "Pass a file or directory path."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Python file or directory (default: cwd)",
            },
        },
        "required": [],
    }

    def execute(self, path: str = ".") -> str:
        try:
            base = Path(path).expanduser().resolve()
            if not base.exists():
                return f"Error: {path} not found"

            if base.is_file():
                if base.suffix != ".py":
                    return f"Error: {path} is not a .py file"
                return _outline_file(base)

            lines: list[str] = []
            files = sorted(base.rglob("*.py"))
            shown = 0
            for fp in files:
                if any(part in _SKIP_DIRS for part in fp.parts):
                    continue
                block = _outline_file(fp, header=str(fp))
                if block:
                    lines.append(block)
                    shown += 1
                if shown >= 50:
                    lines.append("... (50 file limit reached)")
                    break

            return "\n\n".join(lines) if lines else "No Python symbols found."
        except Exception as e:
            return f"Error: {e}"


def _outline_file(path: Path, header: str | None = None) -> str:
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as e:
        return f"{header or path}: syntax error at line {e.lineno}: {e.msg}"
    except OSError as e:
        return f"Error reading {path}: {e}"

    rows: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            rows.append(f"  L{node.lineno}: def {node.name}{_format_args(node)}")
        elif isinstance(node, ast.ClassDef):
            rows.append(f"  L{node.lineno}: class {node.name}")
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    rows.append(f"    L{item.lineno}: def {item.name}{_format_args(item)}")

    if not rows:
        return ""

    title = header or str(path)
    return f"{title}\n" + "\n".join(rows)


def _format_args(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    try:
        args = [a.arg for a in node.args.args[:4]]
        suffix = ", ..." if len(node.args.args) > 4 else ""
        inner = ", ".join(args) + suffix
        return f"({inner})"
    except Exception:
        return "(...)"
