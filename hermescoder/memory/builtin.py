"""Built-in file-backed memory provider."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .paths import resolve_memory_dir
from .project_md import project_md_enabled, read_project_md_blocks
from .provider import MemoryProvider
from .store import MemoryStore, scan_memory_content

if TYPE_CHECKING:
    from hermescoder.llm import LLM

MEMORY_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "memory",
        "description": (
            "Manage persistent curated memory across sessions. Two stores:\n"
            "- 'user': user preferences, communication style, role\n"
            "- 'memory': environment facts, project conventions, lessons learned\n\n"
            "Save proactively when you learn stable facts that cannot be derived from code. "
            "Do NOT save file paths, git history, temporary task state, or multi-step workflows "
            "(use save_skill for procedures/checklists).\n\n"
            "Actions: add (new entry), replace (update via old_text match), remove."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["add", "replace", "remove"],
                },
                "target": {
                    "type": "string",
                    "enum": ["memory", "user"],
                    "description": "'memory' for agent notes, 'user' for user profile",
                },
                "content": {
                    "type": "string",
                    "description": "Entry content (required for add/replace)",
                },
                "old_text": {
                    "type": "string",
                    "description": "Unique substring identifying entry to replace/remove",
                },
            },
            "required": ["action", "target"],
        },
    },
}

_EXTRACT_SYNC_PROMPT = (
    "Extract at most ONE durable fact worth remembering across future sessions "
    "from this conversation turn. Return ONLY the fact as plain text, or 'NONE' if nothing qualifies.\n\n"
    "Save: user preferences, corrections, project decisions, external system pointers.\n"
    "Do NOT save: file paths, code patterns, git history, temporary task progress, "
    "multi-step workflows or checklists (those belong in save_skill, not memory)."
)

_EXTRACT_COMPRESS_PROMPT = (
    "Extract key insights from the conversation segment below that must survive "
    "context compression. Return concise bullet points (max 5), or 'NONE'.\n\n"
    "Focus on decisions, preferences, blockers, and non-derivable facts.\n"
    "Do NOT extract multi-step procedures or checklists — those belong in save_skill."
)


def _flatten_messages(messages: list[dict[str, Any]], limit: int = 12000) -> str:
    parts = []
    for msg in messages:
        role = msg.get("role", "?")
        text = msg.get("content") or ""
        if text:
            parts.append(f"[{role}] {text[:500]}")
    return "\n".join(parts)[:limit]


def _parse_extraction(text: str) -> str | None:
    cleaned = (text or "").strip()
    if not cleaned or cleaned.upper() == "NONE":
        return None
    if scan_memory_content(cleaned):
        return None
    return cleaned


def _keyword_prefetch(query: str, store: MemoryStore) -> str:
    """Simple keyword recall — teaching-friendly, no extra LLM call."""
    words = {w.lower() for w in re.findall(r"[a-zA-Z0-9_]{3,}", query.lower())}
    if not words:
        return ""

    hits: list[str] = []
    for target, entries in (("memory", store.memory_entries), ("user", store.user_entries)):
        for entry in entries:
            entry_words = set(re.findall(r"[a-zA-Z0-9_]{3,}", entry.lower()))
            if words & entry_words:
                label = "USER" if target == "user" else "MEMORY"
                hits.append(f"- [{label}] {entry}")

    return "\n".join(hits[:5])


def _merge_prefetch_parts(*parts: str) -> str:
    """Join non-empty prefetch sections, dropping duplicate lines."""
    seen: set[str] = set()
    blocks: list[str] = []
    for part in parts:
        part = (part or "").strip()
        if not part:
            continue
        lines = []
        for line in part.splitlines():
            key = line.strip()
            if key and key not in seen:
                seen.add(key)
                lines.append(line)
        if lines:
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


class BuiltinMemoryProvider(MemoryProvider):
    name = "builtin"

    def __init__(
        self,
        memory_dir=None,
        memory_char_limit: int = 2200,
        user_char_limit: int = 1375,
        llm: LLM | None = None,
        auto_sync: bool = True,
        auto_persist_on_compress: bool = False,
        project_md: bool | None = None,
    ):
        self._memory_dir = memory_dir
        self._memory_char_limit = memory_char_limit
        self._user_char_limit = user_char_limit
        self.llm = llm
        self.auto_sync = auto_sync
        self.auto_persist_on_compress = auto_persist_on_compress
        self._project_md = project_md_enabled() if project_md is None else project_md
        self.store: MemoryStore | None = None
        self._manual_write_this_turn = False
        self._queued_prefetch: str = ""
        self._start_path: Path | None = None

    def initialize(self, session_id: str = "", **kwargs: Any) -> None:
        memory_dir = self._memory_dir or resolve_memory_dir(
            kwargs.get("memory_dir_override"),
            kwargs.get("start_path"),
        )
        self.store = MemoryStore(
            memory_dir=memory_dir,
            memory_char_limit=self._memory_char_limit,
            user_char_limit=self._user_char_limit,
        )
        self.store.load_from_disk()
        self._manual_write_this_turn = False
        self._queued_prefetch = ""
        start = kwargs.get("start_path")
        self._start_path = Path(start).resolve() if start else None

    def system_prompt_block(self) -> str:
        if not self.store:
            return ""
        snapshot = self.store.render_snapshot()
        if not snapshot.strip():
            return ""
        return (
            "# Persistent Memory (session snapshot)\n"
            f"{snapshot}\n\n"
            "Use the memory tool to update disk; /memory reload (or a new session) refreshes this snapshot."
        )

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        if not self.store:
            return ""
        queued = self._queued_prefetch
        self._queued_prefetch = ""
        project_block = ""
        if self._project_md:
            project_block = read_project_md_blocks(self._start_path)
        keyword_block = _keyword_prefetch(query, self.store)
        return _merge_prefetch_parts(queued, project_block, keyword_block)

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        if not self.store:
            return
        self._queued_prefetch = _keyword_prefetch(query, self.store)

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        skip: bool = False,
    ) -> None:
        if skip or not self.auto_sync or not self.store or not self.llm:
            return
        if self._manual_write_this_turn:
            self._manual_write_this_turn = False
            return

        prompt = f"{_EXTRACT_SYNC_PROMPT}\n\n[user]\n{user_content[:4000]}\n\n[assistant]\n{assistant_content[:4000]}"
        fact = self._llm_extract(prompt)
        if fact:
            self.store.add("memory", fact)

    def on_pre_compress(self, messages: list[dict[str, Any]]) -> str:
        if not self.store or not self.llm or len(messages) < 4:
            return ""

        flat = _flatten_messages(messages)
        prompt = f"{_EXTRACT_COMPRESS_PROMPT}\n\n{flat}"
        insights = self._llm_extract(prompt, allow_bullets=True)
        if not insights:
            return ""

        if self.auto_persist_on_compress:
            for line in insights.splitlines():
                line = line.lstrip("-•* ").strip()
                if line and line.upper() != "NONE":
                    result = self.store.add("memory", line)
                    if not result.get("success"):
                        break

        return insights

    def on_session_end(self, messages: list[dict[str, Any]]) -> None:
        if not self.store or not self.llm or not messages:
            return
        user_msgs = [m.get("content", "") for m in messages if m.get("role") == "user"]
        asst_msgs = [m.get("content", "") for m in messages if m.get("role") == "assistant"]
        if not user_msgs or not asst_msgs:
            return
        self.sync_turn(user_msgs[-1], asst_msgs[-1], skip=self._manual_write_this_turn)

    def on_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
        **kwargs: Any,
    ) -> None:
        self._manual_write_this_turn = False
        self._queued_prefetch = ""
        if reset and self.store:
            self.store.load_from_disk()

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        return

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return [MEMORY_TOOL_SCHEMA]

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
        if tool_name != "memory" or not self.store:
            return json.dumps({"success": False, "error": "Memory store not initialized."})

        action = args.get("action", "")
        target = args.get("target", "memory")
        content = args.get("content", "")
        old_text = args.get("old_text", "")

        if action == "add":
            result = self.store.add(target, content)
        elif action == "replace":
            result = self.store.replace(target, old_text, content)
        elif action == "remove":
            result = self.store.remove(target, old_text)
        else:
            result = {"success": False, "error": f"Unknown action '{action}'."}

        if result.get("success"):
            self._manual_write_this_turn = True

        usage = self.store.char_usage()
        result["usage"] = usage.get(target, usage["memory"])
        result["live_state"] = self.store.render_live(target)
        return json.dumps(result, ensure_ascii=False)

    def mark_manual_write(self) -> None:
        self._manual_write_this_turn = True

    def begin_turn(self) -> None:
        self._manual_write_this_turn = False

    def _llm_extract(self, prompt: str, allow_bullets: bool = False) -> str | None:
        if not self.llm:
            return None
        try:
            resp = self.llm.chat(
                messages=[
                    {"role": "system", "content": "You extract durable memory facts. Be concise."},
                    {"role": "user", "content": prompt},
                ],
            )
            text = (resp.content or "").strip()
            if allow_bullets:
                if text.upper() == "NONE":
                    return None
                return text
            return _parse_extraction(text)
        except Exception:
            return None
