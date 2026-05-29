"""Core agent loop.

This is the heart of Hermescoder.  The pattern is simple:

    user message -> LLM (with tools) -> tool calls? -> execute -> loop
                                      -> text reply? -> return to user

It keeps looping until the LLM responds with plain text (no tool calls),
which means it's done working and ready to report back.
"""

import concurrent.futures
import uuid
from pathlib import Path

from .llm import LLM
from .tools import ALL_TOOLS
from .tools.base import Tool
from .tools.agent import AgentTool
from .tools.skill import SkillTool
from .tools.save_skill import SaveSkillTool
from .tools.memory import MemoryTool
from .prompt import system_prompt
from .context import ContextManager
from .skills import SkillRegistry, discover_skills
from .memory import (
    BuiltinMemoryProvider,
    MemoryManager,
    build_memory_context_block,
)


class Agent:
    def __init__(
        self,
        llm: LLM,
        tools: list[Tool] | None = None,
        skills: SkillRegistry | None = None,
        memory: MemoryManager | None = None,
        skills_dir=None,
        skill_save_enabled: bool = True,
        max_context_tokens: int = 128_000,
        max_rounds: int = 50,
        memory_enabled: bool = True,
        memory_dir=None,
        memory_char_limit: int = 2200,
        user_char_limit: int = 1375,
        memory_auto_sync: bool = True,
        memory_auto_persist: bool = False,
    ):
        self.llm = llm
        self.tools = tools if tools is not None else ALL_TOOLS
        if not memory_enabled:
            self.tools = [t for t in self.tools if t.name != "memory"]
        if not skill_save_enabled:
            self.tools = [t for t in self.tools if t.name != "save_skill"]
        self.skills = skills if skills is not None else discover_skills(
            skills_dir=Path(skills_dir) if skills_dir else None
        )
        self.loaded_skills: set[str] = set()
        self.messages: list[dict] = []
        self.context = ContextManager(max_tokens=max_context_tokens)
        self.max_rounds = max_rounds
        self.session_id = f"session_{uuid.uuid4().hex[:12]}"

        self.memory = memory if memory is not None else MemoryManager()
        self.memory.enabled = memory_enabled
        if memory is None and memory_enabled:
            builtin = BuiltinMemoryProvider(
                memory_dir=memory_dir,
                memory_char_limit=memory_char_limit,
                user_char_limit=user_char_limit,
                llm=llm,
                auto_sync=memory_auto_sync,
                auto_persist_on_compress=memory_auto_persist,
            )
            self.memory.add_provider(builtin)
            self.memory.initialize_all(session_id=self.session_id, memory_dir_override=memory_dir)

        self._original_user_input = ""
        self._rebuild_system()

        for t in self.tools:
            if isinstance(t, AgentTool):
                t._parent_agent = self
            if isinstance(t, SkillTool):
                t._parent_agent = self
                t._registry = self.skills
            if isinstance(t, SaveSkillTool):
                t._parent_agent = self
                t._registry = self.skills
            if isinstance(t, MemoryTool):
                t._parent_agent = self
                t._manager = self.memory

    def _rebuild_system(self):
        memory_block = self.memory.build_system_prompt() if self.memory.enabled else None
        self._system = system_prompt(
            self.tools,
            skills=self.skills if len(self.skills) > 0 else None,
            loaded_skills=self.loaded_skills or None,
            memory_snapshot=memory_block,
            show_memory_vs_skills=self.memory.enabled or any(
                t.name in ("load_skill", "save_skill") for t in self.tools
            ),
        )

    def _full_messages(self) -> list[dict]:
        return [{"role": "system", "content": self._system}] + self.messages

    def _tool_schemas(self) -> list[dict]:
        schemas = [t.schema() for t in self.tools]
        if self.memory.enabled:
            memory_schemas = self.memory.get_all_tool_schemas()
            existing = {s["function"]["name"] for s in schemas}
            for schema in memory_schemas:
                name = schema["function"]["name"]
                if name not in existing:
                    schemas.append(schema)
        return schemas

    def _find_tool(self, name: str) -> Tool | None:
        for t in self.tools:
            if t.name == name:
                return t
        return None

    def chat(self, user_input: str, on_token=None, on_tool=None) -> str:
        """Process one user message. May involve multiple LLM/tool rounds."""
        self._original_user_input = user_input
        builtin = self.memory.get_builtin()
        if isinstance(builtin, BuiltinMemoryProvider):
            builtin.begin_turn()

        prefetched = self.memory.prefetch_all(user_input, session_id=self.session_id)
        if prefetched:
            user_input = build_memory_context_block(prefetched) + user_input

        self.messages.append({"role": "user", "content": user_input})
        self.context.maybe_compress(self.messages, self.llm, memory_manager=self.memory)

        for _ in range(self.max_rounds):
            resp = self.llm.chat(
                messages=self._full_messages(),
                tools=self._tool_schemas(),
                on_token=on_token,
            )

            if not resp.tool_calls:
                self.messages.append(resp.message)
                self.memory.sync_all(
                    self._original_user_input,
                    resp.content or "",
                    session_id=self.session_id,
                )
                self.memory.queue_prefetch_all(self._original_user_input, session_id=self.session_id)
                return resp.content

            self.messages.append(resp.message)

            if len(resp.tool_calls) == 1:
                tc = resp.tool_calls[0]
                if on_tool:
                    on_tool(tc.name, tc.arguments)
                result = self._exec_tool(tc)
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })
            else:
                results = self._exec_tools_parallel(resp.tool_calls, on_tool)
                for tc, result in zip(resp.tool_calls, results):
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })

            self.context.maybe_compress(self.messages, self.llm, memory_manager=self.memory)

        return "(reached maximum tool-call rounds)"

    def _exec_tool(self, tc) -> str:
        """Execute a single tool call, returning the result string."""
        if self.memory.enabled and self.memory.has_tool(tc.name):
            return self.memory.handle_tool_call(tc.name, tc.arguments)

        tool = self._find_tool(tc.name)
        if tool is None:
            return f"Error: unknown tool '{tc.name}'"
        try:
            return tool.execute(**tc.arguments)
        except TypeError as e:
            return f"Error: bad arguments for {tc.name}: {e}"
        except Exception as e:
            return f"Error executing {tc.name}: {e}"

    def _exec_tools_parallel(self, tool_calls, on_tool=None) -> list[str]:
        """Run multiple tool calls concurrently using threads."""
        for tc in tool_calls:
            if on_tool:
                on_tool(tc.name, tc.arguments)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(self._exec_tool, tc) for tc in tool_calls]
            return [f.result() for f in futures]

    def reset(self):
        """Clear conversation history."""
        self.messages.clear()
        self.loaded_skills.clear()
        self.session_id = f"session_{uuid.uuid4().hex[:12]}"
        self.memory.on_session_switch(self.session_id, reset=True)
        self._rebuild_system()

    def reload_memory_snapshot(self) -> bool:
        """Reload MEMORY.md / USER.md from disk and refresh the frozen system prompt snapshot."""
        builtin = self.memory.get_builtin()
        if not isinstance(builtin, BuiltinMemoryProvider) or builtin.store is None:
            return False
        builtin.store.load_from_disk()
        self._rebuild_system()
        return True

    def shutdown_memory(self):
        """End session and shut down memory providers."""
        self.memory.on_session_end(self.messages)
        self.memory.shutdown_all()
