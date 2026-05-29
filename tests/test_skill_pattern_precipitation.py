"""实机三阶段测试：tree+outline 重复模式 → save_skill → load_skill 节省往返。

运行：
    pytest tests/test_skill_pattern_precipitation.py -v

或演示脚本（带控制台输出）：
    python examples/skill_pattern_precipitation_live.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermescoder.skills import parse_skill_file, sanitize_skill_name
from tests.skill_pattern_harness import (
    FIXTURE_ROOT,
    SKILL_NAME,
    build_phase1_script,
    run_three_phase_scenario,
)


@pytest.fixture
def scenario_env(tmp_path, monkeypatch):
    """隔离 skills 目录，并将 cwd 指向 fixture 项目。"""
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    monkeypatch.chdir(FIXTURE_ROOT)
    return FIXTURE_ROOT, skills_dir


def test_sanitize_skill_name_matches_file():
    assert sanitize_skill_name("review_file_structure") == SKILL_NAME


def test_phase1_script_uses_tree_then_outline():
    script = build_phase1_script()
    names = [tc.name for step in script for tc in (step.tool_calls or [])]
    assert names.count("tree") == 3
    assert names.count("outline") == 3
    # 每个文件两轮工具调用（tree 与 outline 分两轮）
    assert names[:6] == ["tree", "outline", "tree", "outline", "tree", "outline"]


def test_three_phase_skill_pattern_precipitation(scenario_env):
    project_root, skills_dir = scenario_env
    result = run_three_phase_scenario(project_root, skills_dir)
    monitor = result["monitor"]
    skill_path = result["skill_path"]

    # --- 阶段二：save_skill 落盘 ---
    assert skill_path.exists(), "阶段二应写入 ~/.claude/skills 风格的 markdown 文件"
    skill = parse_skill_file(skill_path)
    assert skill is not None
    assert skill.name == SKILL_NAME
    body_lower = skill.body.lower()
    assert "tree" in body_lower
    assert "outline" in body_lower

    phase2_tools = monitor.tools_for_turn("2", 1)
    assert "save_skill" in phase2_tools

    # --- 阶段一：每轮 tree → outline（旧套路）---
    for turn in (1, 2, 3):
        tools = monitor.tools_for_turn("1", turn)
        assert tools[:2] == ["tree", "outline"], f"阶段一轮次 {turn} 应为 tree 再 outline"

    # --- 阶段三：首个工具必须是 load_skill，且不能先 tree ---
    phase3_first = monitor.first_tool_for_turn("3", 1)
    assert phase3_first == "load_skill", (
        "阶段三首轮应先 load_skill，而不是直接 tree/outline"
    )
    phase3_tools = monitor.tools_for_turn("3", 1)
    assert phase3_tools[0] == "load_skill"
    if "tree" in phase3_tools:
        assert phase3_tools.index("tree") > phase3_tools.index("load_skill")

    # 阶段三：load_skill 后 tree+outline 应在同一次 LLM 响应中连续出现（并行工具调用）
    assert phase3_tools == ["load_skill", "tree", "outline"], (
        "阶段三应先 load_skill，再在同轮并行 tree 与 outline"
    )
    phase1_tool_rounds = sum(
        1 for r in monitor.records if r.phase == "1" and r.name == "tree"
    )
    phase3_explore_rounds = sum(
        1 for r in monitor.records if r.phase == "3" and r.name in ("tree", "outline")
    )
    assert phase3_explore_rounds == 2
    assert phase1_tool_rounds == 3

    # --- 往返次数：阶段三 load 后 tree+outline 合并为 1 次 LLM 工具轮（阶段一需 2 次）---
    assert result["phase1_tree_outline_llm_calls_per_file"] == 2
    assert result["phase3_tree_outline_llm_calls"] == 1

    # --- Token：新 Session 阶段三应低于阶段一第 3 轮结束后的累积上下文 ---
    phase3_tokens = result["phase3_tokens"]
    phase1_bloated = result["phase1_last_turn_tokens"]
    assert phase3_tokens < phase1_bloated, (
        f"阶段三新会话 tokens ({phase3_tokens}) 应低于阶段一第三轮后 "
        f"累积 tokens ({phase1_bloated})"
    )
    assert len(result["llm"].prompt_tokens_per_call) == 3


def test_save_skill_json_roundtrip(scenario_env, tmp_path):
    """save_skill 工具返回可解析 JSON。"""
    from hermescoder.skills import discover_skills
    from hermescoder.tools.save_skill import SaveSkillTool

    _, skills_dir = scenario_env
    registry = discover_skills(skills_dir=skills_dir)
    tool = SaveSkillTool()
    tool._registry = registry
    raw = tool.execute(
        action="create",
        name=SKILL_NAME,
        description="test",
        content="1. tree\n2. outline",
    )
    data = json.loads(raw)
    assert data["success"] is True
    assert (skills_dir / f"{SKILL_NAME}.md").exists()
