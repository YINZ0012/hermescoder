"""Demo: TF-IDF vector prefetch vs keyword prefetch (no API key).

Run from repo root:
    python examples/memory_vector_demo.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from memory_provider_vector_stub import VectorMemoryProvider

from hermescoder.memory import BuiltinMemoryProvider, MemoryStore


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="HERMESCODER-vector-demo-"))
    store = MemoryStore(tmp)
    store.load_from_disk()
    store.add("memory", "pytest is the test runner for this project")
    store.add("memory", "deploy staging with docker compose on port 8080")
    store.add("user", "Prefers concise Chinese replies")

    builtin = BuiltinMemoryProvider(memory_dir=tmp, project_md=False)
    builtin.initialize(session_id="demo")
    vector = VectorMemoryProvider(tmp)
    vector.initialize(session_id="demo")

    query = "how do we run pytest for this project?"
    print(f"=== Query: {query!r} ===\n")
    print("[keyword prefetch]")
    print(builtin.prefetch(query) or "(no match)")
    print("\n[vector TF-IDF prefetch]")
    print(vector.prefetch(query) or "(no match)")
    print("\n=== Demo complete ===")


if __name__ == "__main__":
    main()
