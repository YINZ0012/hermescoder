"""Demo: Hermes-style memory precipitation in Hermescoder.

Run from repo root:
    python examples/demo_memory_precipitation.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from hermescoder.context import ContextManager
from hermescoder.memory import BuiltinMemoryProvider, MemoryManager, MemoryStore


class MockLLM:
    """Fake LLM — returns canned extraction text without API key."""

    def __init__(self, response: str):
        self.response = response
        self.calls: list[dict] = []

    def chat(self, messages, tools=None, on_token=None):
        self.calls.append(messages)

        class Resp:
            content = self.response
            tool_calls = None
            message = {"role": "assistant", "content": self.response}

        return Resp()


def main():
    tmp = Path(tempfile.mkdtemp(prefix="HERMESCODER-memory-demo-"))
    print(f"=== Demo memory dir: {tmp} ===\n")

    # 1) Frozen snapshot vs live state
    store = MemoryStore(tmp)
    store.load_from_disk()
    store.add("user", "Prefers Chinese replies")
    store.load_from_disk()  # re-load to refresh snapshot as session start would
    snapshot_at_start = store.render_snapshot()

    store.add("memory", "Always run pytest before commit")
    print("[1] Frozen snapshot (fixed at session start):")
    print(snapshot_at_start or "(empty)")
    print("\n[1] Live state (after mid-session write, snapshot unchanged):")
    print(store.render_live())
    print("Snapshot still:", "unchanged" if store.render_snapshot() == snapshot_at_start else "CHANGED")
    print()

    # 2) memory tool roundtrip
    provider = BuiltinMemoryProvider(memory_dir=tmp)
    provider.initialize(session_id="demo")
    manager = MemoryManager()
    manager.add_provider(provider)

    result = json.loads(
        manager.handle_tool_call(
            "memory",
            {"action": "add", "target": "memory", "content": "Use edit_file for small diffs"},
        )
    )
    print("[2] memory tool add:")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print()

    # 3) sync_turn auto-extract (mock LLM)
    sync_llm = MockLLM("User dislikes trailing summaries in every reply")
    sync_provider = BuiltinMemoryProvider(memory_dir=tmp, llm=sync_llm, auto_sync=True)
    sync_provider.initialize(session_id="demo-sync")
    sync_provider.sync_turn(
        "don't summarize at the end of every message",
        "Got it, I'll keep replies concise.",
    )
    print("[3] sync_turn extracted into MEMORY.md:")
    print(sync_provider.store.render_live("memory"))
    print()

    # 4) on_pre_compress → injected into compression summary
    compress_llm = MockLLM("- Decision: migrate auth to JWT\n- Blocker: tests failing on Windows")
    compress_provider = BuiltinMemoryProvider(memory_dir=tmp, llm=compress_llm)
    compress_provider.initialize(session_id="demo-compress")
    manager2 = MemoryManager()
    manager2.add_provider(compress_provider)

    messages = []
    for i in range(20):
        messages.append({"role": "user", "content": f"step {i}: refactor auth module " + "x" * 200})
        messages.append({"role": "assistant", "content": f"done step {i} " + "y" * 200})

    ctx = ContextManager(max_tokens=2000)
    ctx._summarize_old(messages, compress_llm, keep_recent=8, memory_manager=manager2)

    system_prompt = compress_llm.calls[-1][0]["content"] if compress_llm.calls else ""
    print("[4] on_pre_compress rescued insights (in compressor system prompt):")
    if "Memory insights" in system_prompt:
        print(system_prompt[system_prompt.index("Memory insights"):][:500])
    else:
        print("(insights embedded in summary request)")
    print("\n[4] Messages after compression:", len(messages), "items")
    print()

    # 5) prefetch keyword recall
    hit = compress_provider.prefetch("how do we run tests on Windows?")
    print("[5] prefetch for query about Windows/tests:")
    print(hit or "(no match)")
    print("\n=== Demo complete ===")


if __name__ == "__main__":
    main()
