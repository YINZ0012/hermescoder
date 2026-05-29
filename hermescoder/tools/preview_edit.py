"""Preview an edit as a unified diff without writing to disk."""

from pathlib import Path

from .base import Tool
from .edit import _unified_diff


class PreviewEditTool(Tool):
    name = "preview_edit"
    description = (
        "Preview an edit_file change as a unified diff without modifying the file. "
        "Use before edit_file when the user wants to review changes first."
    )
    parameters = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Path to the file to preview",
            },
            "old_string": {
                "type": "string",
                "description": "Exact text to find (must be unique in file)",
            },
            "new_string": {
                "type": "string",
                "description": "Replacement text",
            },
        },
        "required": ["file_path", "old_string", "new_string"],
    }

    def execute(self, file_path: str, old_string: str, new_string: str) -> str:
        try:
            path = Path(file_path).expanduser().resolve()
            if not path.exists():
                return f"Error: {file_path} not found"

            content = path.read_text()
            occurrences = content.count(old_string)

            if occurrences == 0:
                preview = content[:500] + ("..." if len(content) > 500 else "")
                return (
                    f"Error: old_string not found in {file_path}.\n"
                    f"File starts with:\n{preview}"
                )
            if occurrences > 1:
                return (
                    f"Error: old_string appears {occurrences} times in {file_path}. "
                    f"Include more surrounding lines to make it unique."
                )

            new_content = content.replace(old_string, new_string, 1)
            diff = _unified_diff(content, new_content, str(path))
            return (
                f"Preview for {file_path} (not applied)\n"
                f"{diff}\n"
                "Call edit_file with the same arguments to apply."
            )
        except Exception as e:
            return f"Error: {e}"
