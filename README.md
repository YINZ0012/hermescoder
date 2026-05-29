# Hermescoder

[![PyPI](https://img.shields.io/pypi/v/hermescoder)](https://pypi.org/project/hermescoder/)
[![Python](https://img.shields.io/badge/python-3.10+-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://github.com/YINZ0012/hermescoder/actions/workflows/ci.yml/badge.svg)](https://github.com/YINZ0012/hermescoder/actions)

[中文](README_CN.md) | [English](README.md) | [Claude Code Architecture Deep Dive (8 articles)](article/)

---

## Origin: the skeleton after peeling 512K lines of TypeScript

In March 2026, a leftover `.map` file in Anthropic's npm package leaked the full Claude Code source: **1,903 files, 512,664 lines of TypeScript**. I spent weeks grinding through all of it and turned the insights into [8 deep-dive articles](article/).

While reading, I kept asking one question: if you strip away enterprise feature flags, the product shell, and all the glue code — what core Agent architecture is actually left?

The answer: about **3,100 lines** of pure Python. That's Hermescoder.

It's not a Claude Code knockoff. It's the [nanoGPT](https://github.com/karpathy/nanoGPT) of coding agents — small enough to fully understand in one afternoon, hardcore enough to faithfully reproduce the ideas that matter (streaming parallel tools, three-layer context compression, Hermes memory precipitation). Fork it and inject your own ideas.

---

## Core design: Claude Code as the bone, Hermes as the soul

Hermescoder's essence comes from two parts:

1. **Claude Code's classic minimal Agent loop** — no heavy Agent framework; just a pure `while(true)` plus multi-threaded tool concurrency.

2. **Hermes-style long-term memory** — mirrors Claude Code's internal `getMemoryFiles()` pipeline: async extraction during sessions, dynamic persistence of project conventions.

---

## Architecture map and source walkthrough

Hermescoder condenses Claude Code's complexity into **32** readable Python files. Below: how the core modules work, with key source excerpts.

### 1. Core Agent loop (`agent.py`)

No heavy framework. A bottom-level `while` loop plus a thread pool for parallel tool execution.

```python
# hermescoder/agent.py — chat() loop excerpt
def chat(self, user_input: str, on_token=None, on_tool=None) -> str:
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
            self.memory.sync_all(self._original_user_input, resp.content or "", ...)
            self.memory.queue_prefetch_all(self._original_user_input, ...)
            return resp.content

        self.messages.append(resp.message)

        if len(resp.tool_calls) == 1:
            tc = resp.tool_calls[0]
            result = self._exec_tool(tc)
            self.messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
        else:
            # Parallel execution (mirrors StreamingToolExecutor)
            results = self._exec_tools_parallel(resp.tool_calls, on_tool)
            for tc, result in zip(resp.tool_calls, results):
                self.messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

        self.context.maybe_compress(self.messages, self.llm, memory_manager=self.memory)

def _exec_tools_parallel(self, tool_calls, on_tool=None) -> list[str]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(self._exec_tool, tc) for tc in tool_calls]
        return [f.result() for f in futures]
```

### 2. Precise search-and-replace editing (`tools/edit.py`)

Full-file rewrites waste tokens and invite hallucinations. We replicated Claude Code's `FileEditTool` with **unique anchor matching + unified diff output**.

```python
# hermescoder/tools/edit.py — EditFileTool.execute()
def execute(self, file_path: str, old_string: str, new_string: str) -> str:
    p = Path(file_path).expanduser().resolve()
    content = p.read_text()
    occurrences = content.count(old_string)

    if occurrences == 0:
        return f"Error: old_string not found in {file_path}."
    if occurrences > 1:
        return (
            f"Error: old_string appears {occurrences} times in {file_path}. "
            f"Include more surrounding lines to make it unique."
        )

    new_content = content.replace(old_string, new_string, 1)
    p.write_text(new_content)
    diff = _unified_diff(content, new_content, str(p))
    return f"Edited {file_path}\n{diff}"
```

### 3. Three-layer context compression (`context.py`)

When long conversations approach the context window limit, Hermescoder doesn't hard-truncate. It triggers three defenses in order: **HISTORY_SNIP** (trim verbose tool output) → **Microcompact** (LLM summary of old turns) → **CONTEXT_COLLAPSE** (hard fold: summary + recent messages only).

```python
# hermescoder/context.py
class ContextManager:
    def maybe_compress(self, messages, llm=None, memory_manager=None) -> bool:
        current = estimate_tokens(messages)

        # Layer 1: snip verbose tool outputs (HISTORY_SNIP)
        if current > self._snip_at:
            if self._snip_tool_outputs(messages):
                current = estimate_tokens(messages)

        # Layer 2: LLM summarize old turns (Microcompact)
        if current > self._summarize_at and len(messages) > 10:
            if self._summarize_old(messages, llm, keep_recent=8, memory_manager=memory_manager):
                current = estimate_tokens(messages)

        # Layer 3: hard collapse (CONTEXT_COLLAPSE)
        if current > self._collapse_at and len(messages) > 4:
            self._hard_collapse(messages, llm, memory_manager=memory_manager)
        return True

    @staticmethod
    def _snip_tool_outputs(messages: list[dict]) -> bool:
        for m in messages:
            if m.get("role") != "tool":
                continue
            content = m.get("content", "")
            if len(content) <= 1500:
                continue
            lines = content.splitlines()
            m["content"] = (
                "\n".join(lines[:3])
                + f"\n... ({len(lines)} lines, snipped to save context) ...\n"
                + "\n".join(lines[-3:])
            )
        return True
```

### 4. Hermes cross-session memory (`memory/`)

Mirrors Claude Code's `getMemoryFiles()`. At turn end or before compression, the Agent extracts project conventions and user preferences into local `MEMORY.md` and `USER.md`; at session start a **frozen snapshot** is injected into the system prompt.

```python
# hermescoder/memory/store.py — freeze snapshot at startup
def load_from_disk(self) -> None:
    self.memory_entries = self._dedupe(self._read_file(self.memory_path))
    self.user_entries = self._dedupe(self._read_file(self.user_path))
    self._system_prompt_snapshot = {
        "memory": self._render_block("memory", self.memory_entries),
        "user": self._render_block("user", self.user_entries),
    }

# hermescoder/memory/builtin.py — sync_turn at turn end
def sync_turn(self, user_content: str, assistant_content: str, *, skip: bool = False) -> None:
    if skip or not self.auto_sync or not self.store or not self.llm:
        return
    prompt = f"{_EXTRACT_SYNC_PROMPT}\n\n[user]\n{user_content[:4000]}\n\n[assistant]\n{assistant_content[:4000]}"
    fact = self._llm_extract(prompt)
    if fact:
        self.store.add("memory", fact)
```

---

## Quick start

### Install

```bash
pip install hermescoder
# Optional: route to closed-source / local models via LiteLLM
pip install 'hermescoder[litellm]'
```

### Minimal library usage

Integrate as a library — credentials load from env vars / `.env` via `Config.from_env()`:

```python
from hermescoder import Agent, LLM, Config

config = Config.from_env()
llm = LLM(
    model=config.model,
    api_key=config.api_key,
    base_url=config.base_url,
)
agent = Agent(llm=llm)
response = agent.chat("Refactor main.py in this directory and extract an abstract factory class")
```

### Custom tool (~15 lines)

```python
from hermescoder.tools.base import Tool

class FetchTool(Tool):
    name = "fetch_url"
    description = "Fetch text content from a URL"
    parameters = {
        "type": "object",
        "properties": {"url": {"type": "string"}},
        "required": ["url"],
    }

    def execute(self, url: str) -> str:
        import urllib.request
        return urllib.request.urlopen(url).read().decode("utf-8")[:4000]
```

---

## Project file map

```
hermescoder/
├── cli.py              # REPL + slash commands
├── agent.py            # Core while(true) loop + threaded tool dispatch
├── llm.py              # Streaming client + exponential backoff retry
├── context.py          # Three-layer context compression
├── session.py          # Session serialize / cold-start resume
├── prompt.py           # Dynamic system prompt assembly
├── skills.py           # Runtime skill hot reload
├── memory/             # Hermes-style long-term memory
│   ├── store.py        # MEMORY.md / USER.md + frozen snapshot
│   ├── builtin.py      # prefetch, sync_turn, on_pre_compress
│   └── manager.py      # MemoryProvider fan-out + safety filtering
└── tools/              # Core atomic tools
    ├── edit.py         # Unique-anchor precise editor
    ├── bash.py         # Shell executor with safety gate
    └── agent.py        # Sub-agent with isolated context
```

---

## Why Hermescoder?

Plenty of Agent frameworks exist — most are over-engineered:

| Dimension | LangChain / AutoGPT etc. | Hermescoder |
|-----------|--------------------------|-------------|
| Code size | Tens of thousands of lines of heavy abstraction | **~3,100 lines core**, readable at a glance |
| Black box | Deep Abstract Class nesting, hard to hack | Plain functions and direct control flow |
| Memory | Crude Vector DB retrieval (easy to lose context) | Declarative document precipitation like Claude Code |
| Purpose | Ship a commercial product | **Strip the shell, hack the core blueprint** |

If you want to study how top-tier Agents are built — or hand-write an AI coder tailored to your workflow — Hermescoder is a solid starting point.

Architecture articles and reading order: [article/00-index_EN.md](article/00-index_EN.md) · [READING_ORDER.md](article/READING_ORDER.md)

Memory demos without a live model:

```bash
python examples/demo_memory_precipitation.py
python examples/memory_vector_demo.py
```

---

## License

MIT. Fork it, submit PRs, or hack your own AI team on top of it.

Maintained by **[YINZ0012](https://github.com/YINZ0012)**.
