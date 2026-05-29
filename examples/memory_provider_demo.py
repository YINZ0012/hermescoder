"""Demo: MemoryManager orchestrating builtin + external MemoryProvider.

Shows why both layers exist:
  - BuiltinMemoryProvider owns MEMORY.md and the memory tool
  - AuditMemoryProvider receives on_memory_write / sync_turn via MemoryManager

Run from repo root:
    PYTHONPATH=. python examples/memory_provider_demo.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
import sys

from hermescoder.memory import BuiltinMemoryProvider, MemoryManager

sys.path.insert(0, str(Path(__file__).resolve().parent))
from memory_provider_stub import AuditMemoryProvider


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="HERMESCODER-memory-mgr-demo-"))
    audit_log = tmp / "audit.jsonl"
    print(f"=== Demo dir: {tmp} ===\n")

    # 1) Build manager: builtin (disk) + external (audit log)
    manager = MemoryManager()
    builtin = BuiltinMemoryProvider(memory_dir=tmp)
    audit = AuditMemoryProvider(audit_log)
    manager.add_provider(builtin)
    manager.add_provider(audit)
    manager.initialize_all(session_id="demo")

    # 2) memory tool goes through manager → builtin; manager notifies audit
    result = json.loads(
        manager.handle_tool_call(
            "memory",
            {"action": "add", "target": "user", "content": "Reply in Chinese"},
        )
    )
    print("[1] memory tool via MemoryManager:")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print()

    # 3) Lifecycle hooks fan out to all providers
    manager.sync_all("hello", "Hi!", session_id="demo")
    print("[2] Audit provider events:")
    print(json.dumps(audit.events, ensure_ascii=False, indent=2))
    print()

    print("[3] System prompt block (from builtin snapshot):")
    print(manager.build_system_prompt() or "(empty)")
    print()
    print("Audit log file:", audit_log)


if __name__ == "__main__":
    main()
