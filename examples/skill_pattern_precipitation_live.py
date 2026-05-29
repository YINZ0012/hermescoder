#!/usr/bin/env python
"""实机三阶段演示：tree+outline 重复 → save_skill → load_skill（无需 API Key）。

在仓库根目录运行：
    python examples/skill_pattern_precipitation_live.py

说明：
- 使用 ScriptLLM 模拟「理想 Agent」在三阶段的工具选择，用于回归测试与教学演示。
- HERMESCODER 的 skill 是 markdown 剧本（~/.claude/skills/*.md），不是 JSON playbook；
  真机 `python -m hermescoder` 需真实 LLM 才会自发 save_skill，本脚本验证的是
  工具链与断言逻辑是否与产品设计一致。

可选：设置 HERMESCODER_SKILLS_DIR 指向临时目录观察落盘文件。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.skill_pattern_harness import FIXTURE_ROOT, run_three_phase_scenario


def main():
    skills_dir = Path(tempfile.mkdtemp(prefix="HERMESCODER-skill-pattern-"))
    print(f"Fixture 项目: {FIXTURE_ROOT}")
    print(f"Skills 目录:  {skills_dir}\n")

    try:
        result = run_three_phase_scenario(
            FIXTURE_ROOT,
            skills_dir,
            on_progress=print,
        )
    except AssertionError as exc:
        print(f"\n[FAIL] {exc}")
        sys.exit(1)

    monitor = result["monitor"]
    skill_path = result["skill_path"]
    p1 = result["phase1_token_slices"][0]
    p3 = result["phase3_tokens"]

    print("\n=== 断言摘要 ===")
    print(f"  skill 文件:     {skill_path} ({'OK' if skill_path.exists() else 'MISSING'})")
    print(f"  阶段二工具:     {monitor.tools_for_turn('2', 1)}")
    print(f"  阶段三首工具:   {monitor.first_tool_for_turn('3', 1)}")
    print(f"  阶段三工具序列: {monitor.tools_for_turn('3', 1)}")
    print(f"  阶段一 tokens:  {p1} (单文件 tree→outline 分两轮)")
    print(f"  阶段三 tokens:  {p3} (load_skill + 并行 tree/outline)")
    print(f"  Token 降幅:     {(1 - p3 / p1) * 100:.1f}%")

    print("\n[PASS] 三阶段 skill 沉淀测试通过。")
    print("\n--- 真机 LLM 提示（复制到 python -m hermescoder）---")
    print(
        "在含 src/auth/login.py 等文件的项目目录下，依次发送阶段一三条消息、"
        "阶段二优化提示、重启后阶段三 models.py 消息；观察是否出现 save_skill / load_skill。"
    )


if __name__ == "__main__":
    main()
