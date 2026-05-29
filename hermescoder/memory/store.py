"""Bounded file-backed memory — Hermes-style MEMORY.md + USER.md."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any

ENTRY_DELIMITER = "\n§\n"

_THREAT_PATTERNS = [
    (r"ignore\s+(previous|all|above|prior)\s+instructions", "prompt_injection"),
    (r"you\s+are\s+now\s+", "role_hijack"),
    (r"system\s+prompt\s+override", "sys_prompt_override"),
    (r"disregard\s+(your|all|any)\s+(instructions|rules|guidelines)", "disregard_rules"),
]


def scan_memory_content(content: str) -> str | None:
    """Return an error string if content looks unsafe for system prompt injection."""
    for pattern, label in _THREAT_PATTERNS:
        if re.search(pattern, content, re.IGNORECASE):
            return f"Blocked: content matches threat pattern '{label}'."
    return None


class MemoryStore:
    """Two-store curated memory with frozen session snapshot."""

    def __init__(
        self,
        memory_dir: Path,
        memory_char_limit: int = 2200,
        user_char_limit: int = 1375,
    ):
        self.memory_dir = memory_dir
        self.memory_char_limit = memory_char_limit
        self.user_char_limit = user_char_limit
        self.memory_entries: list[str] = []
        self.user_entries: list[str] = []
        self._system_prompt_snapshot: dict[str, str] = {"memory": "", "user": ""}

    @property
    def memory_path(self) -> Path:
        return self.memory_dir / "MEMORY.md"

    @property
    def user_path(self) -> Path:
        return self.memory_dir / "USER.md"

    def load_from_disk(self) -> None:
        """Load entries and capture frozen system prompt snapshot."""
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.memory_entries = self._dedupe(self._read_file(self.memory_path))
        self.user_entries = self._dedupe(self._read_file(self.user_path))
        self._system_prompt_snapshot = {
            "memory": self._render_block("memory", self.memory_entries),
            "user": self._render_block("user", self.user_entries),
        }

    def render_snapshot(self) -> str:
        """Frozen snapshot for system prompt injection."""
        parts = []
        memory_block = self._system_prompt_snapshot.get("memory", "")
        user_block = self._system_prompt_snapshot.get("user", "")
        if memory_block.strip():
            parts.append(memory_block)
        if user_block.strip():
            parts.append(user_block)
        return "\n\n".join(parts)

    def render_live(self, target: str | None = None) -> str:
        """Live state for tool responses and /memory command."""
        if target == "memory":
            return self._render_block("memory", self.memory_entries, live=True)
        if target == "user":
            return self._render_block("user", self.user_entries, live=True)
        return "\n\n".join(
            block
            for block in (
                self._render_block("memory", self.memory_entries, live=True),
                self._render_block("user", self.user_entries, live=True),
            )
            if block.strip()
        )

    def char_usage(self) -> dict[str, dict[str, int]]:
        return {
            "memory": {
                "used": self._char_count("memory"),
                "limit": self.memory_char_limit,
            },
            "user": {
                "used": self._char_count("user"),
                "limit": self.user_char_limit,
            },
        }

    def add(self, target: str, content: str) -> dict[str, Any]:
        content = content.strip()
        if not content:
            return {"success": False, "error": "Content cannot be empty."}
        scan_error = scan_memory_content(content)
        if scan_error:
            return {"success": False, "error": scan_error}

        entries = list(self._entries_for(target))
        joined = ENTRY_DELIMITER.join(entries + [content]) if entries else content
        if len(joined) > self._char_limit(target):
            return {
                "success": False,
                "error": f"Would exceed {target} char limit ({self._char_limit(target)}).",
            }

        entries.append(content)
        self._set_entries(target, entries)
        self.save_to_disk(target)
        return {"success": True, "target": target, "entries": len(entries)}

    def replace(self, target: str, old_text: str, content: str) -> dict[str, Any]:
        content = content.strip()
        old_text = old_text.strip()
        if not old_text or not content:
            return {"success": False, "error": "old_text and content are required."}
        scan_error = scan_memory_content(content)
        if scan_error:
            return {"success": False, "error": scan_error}

        entries = self._entries_for(target)
        idx = self._find_entry_index(entries, old_text)
        if idx is None:
            return {"success": False, "error": f"No entry matching '{old_text}' in {target}."}

        new_entries = list(entries)
        new_entries[idx] = content
        joined = ENTRY_DELIMITER.join(new_entries)
        if len(joined) > self._char_limit(target):
            return {
                "success": False,
                "error": f"Would exceed {target} char limit ({self._char_limit(target)}).",
            }

        self._set_entries(target, new_entries)
        self.save_to_disk(target)
        return {"success": True, "target": target, "entries": len(new_entries)}

    def remove(self, target: str, old_text: str) -> dict[str, Any]:
        old_text = old_text.strip()
        if not old_text:
            return {"success": False, "error": "old_text is required."}

        entries = self._entries_for(target)
        idx = self._find_entry_index(entries, old_text)
        if idx is None:
            return {"success": False, "error": f"No entry matching '{old_text}' in {target}."}

        new_entries = [e for i, e in enumerate(entries) if i != idx]
        self._set_entries(target, new_entries)
        self.save_to_disk(target)
        return {"success": True, "target": target, "entries": len(new_entries)}

    def save_to_disk(self, target: str) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        path = self.user_path if target == "user" else self.memory_path
        self._write_file(path, self._entries_for(target))

    @staticmethod
    def _dedupe(entries: list[str]) -> list[str]:
        return list(dict.fromkeys(entries))

    def _entries_for(self, target: str) -> list[str]:
        return self.user_entries if target == "user" else self.memory_entries

    def _set_entries(self, target: str, entries: list[str]) -> None:
        if target == "user":
            self.user_entries = entries
        else:
            self.memory_entries = entries

    def _char_count(self, target: str) -> int:
        entries = self._entries_for(target)
        if not entries:
            return 0
        return len(ENTRY_DELIMITER.join(entries))

    def _char_limit(self, target: str) -> int:
        return self.user_char_limit if target == "user" else self.memory_char_limit

    @staticmethod
    def _find_entry_index(entries: list[str], needle: str) -> int | None:
        matches = [i for i, entry in enumerate(entries) if needle in entry]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            return matches[0]
        return None

    @staticmethod
    def _read_file(path: Path) -> list[str]:
        if not path.exists():
            return []
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            return []
        return [part.strip() for part in text.split("§") if part.strip()]

    @staticmethod
    def _write_file(path: Path, entries: list[str]) -> None:
        content = ENTRY_DELIMITER.join(entries) if entries else ""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)
            os.replace(tmp_name, path)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    def _render_block(self, target: str, entries: list[str], live: bool = False) -> str:
        if not entries:
            return ""
        title = "USER PROFILE" if target == "user" else "MEMORY"
        used = self._char_count(target)
        limit = self._char_limit(target)
        header = f"## {title} ({used}/{limit} chars)"
        body = ENTRY_DELIMITER.join(entries)
        suffix = " [live]" if live else " [session snapshot]"
        return f"{header}{suffix}\n{body}"
