"""Harness for skill pattern precipitation (tree + outline → save_skill → load_skill).

Used by tests/test_skill_pattern_precipitation.py and examples/skill_pattern_precipitation_live.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from hermescoder.agent import Agent
from hermescoder.context import estimate_tokens
from hermescoder.llm import LLMResponse, ToolCall
from hermescoder.skills import discover_skills, sanitize_skill_name

SKILL_NAME = "review-file-structure"
SKILL_BODY = """# 新文件结构体检（tree + outline）

对任意 Python 新文件 `FILE`：

1. 调用 **tree**：`path` = `FILE` 的父目录（例如 `src/auth`）
2. 调用 **outline**：`path` = `FILE` 的完整路径
3. 根据 tree 与 outline 输出，用简短中文说明：目录上下文、主要 class/function、潜在风险点

不要对同一任务重复多轮「先 tree 再 outline」——应在本轮内连续完成上述两步后再总结。
"""

FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures" / "skill_pattern_project"


@dataclass
class ToolRecord:
    phase: str
    user_turn: int
    round_idx: int
    name: str
    arguments: dict


class ToolCallMonitor:
    """Records tool invocations per user turn."""

    def __init__(self):
        self.records: list[ToolRecord] = []
        self._phase = "1"
        self._user_turn = 0
        self._round_idx = 0

    def set_phase(self, phase: str):
        self._phase = phase
        self._user_turn = 0
        self._round_idx = 0

    def begin_user_turn(self):
        self._user_turn += 1
        self._round_idx = 0

    def callback(self, name: str, arguments: dict):
        self.records.append(
            ToolRecord(
                phase=self._phase,
                user_turn=self._user_turn,
                round_idx=self._round_idx,
                name=name,
                arguments=arguments,
            )
        )
        self._round_idx += 1

    def tools_for_turn(self, phase: str, user_turn: int) -> list[str]:
        return [r.name for r in self.records if r.phase == phase and r.user_turn == user_turn]

    def first_tool_for_turn(self, phase: str, user_turn: int) -> str | None:
        names = self.tools_for_turn(phase, user_turn)
        return names[0] if names else None

    def clear(self):
        self.records.clear()
        self._user_turn = 0
        self._round_idx = 0


class ScriptLLM:
    """Deterministic LLM that replays a scripted agent plan (no API key)."""

    model = "scripted-test"

    def __init__(self, script: list[LLMResponse]):
        self._script = list(script)
        self._index = 0
        self.prompt_tokens_per_call: list[int] = []

    def reset(self, script: list[LLMResponse] | None = None):
        if script is not None:
            self._script = list(script)
        self._index = 0
        self.prompt_tokens_per_call = []

    def chat(self, messages, tools=None, on_token=None):
        if self._index >= len(self._script):
            raise RuntimeError(f"ScriptLLM exhausted at step {self._index}")
        self.prompt_tokens_per_call.append(estimate_tokens(messages))
        resp = self._script[self._index]
        self._index += 1
        return resp


def _tc(tool_name: str, **arguments) -> ToolCall:
    return ToolCall(
        id=f"call_{tool_name}_{id(arguments)}",
        name=tool_name,
        arguments=arguments,
    )


def _text(content: str) -> LLMResponse:
    return LLMResponse(content=content)


def _tools(*calls: ToolCall) -> LLMResponse:
    return LLMResponse(content="", tool_calls=list(calls))


def parent_dir(file_path: str) -> str:
    return str(Path(file_path).parent).replace("\\", "/")


def build_phase1_script() -> list[LLMResponse]:
    """Three user turns: each uses tree → outline → report (sequential tool rounds)."""
    files = [
        ("src/auth/login.py", "login"),
        ("src/payment/stripe.py", "stripe"),
        ("src/utils/logger.py", "logger"),
    ]
    script: list[LLMResponse] = []
    for file_path, label in files:
        script.append(_tools(_tc("tree", path=parent_dir(file_path))))
        script.append(_tools(_tc("outline", path=file_path)))
        script.append(_text(f"结构报告（{label}）：已用 tree + outline 完成体检。"))
    return script


def build_phase2_script() -> list[LLMResponse]:
    """User asks to optimize; agent saves skill then replies."""
    return [
        _tools(
            _tc(
                "save_skill",
                action="create",
                name=SKILL_NAME,
                description="快速体检新文件：先 tree 父目录，再 outline 目标文件",
                content=SKILL_BODY,
            )
        ),
        _text(
            f"已将「tree + outline」体检流程固化为 skill `{SKILL_NAME}`。"
            "下次看新文件时我会先 load_skill，再按剧本执行。"
        ),
    ]


def build_phase3_script(file_path: str = "src/database/models.py") -> list[LLMResponse]:
    """Fresh session: load_skill first, then tree+outline in one parallel round."""
    return [
        _tools(_tc("load_skill", name=SKILL_NAME)),
        _tools(
            _tc("tree", path=parent_dir(file_path)),
            _tc("outline", path=file_path),
        ),
        _text("结构报告（models）：已通过 load_skill 剧本完成 tree + outline 体检。"),
    ]


def build_full_script() -> list[LLMResponse]:
    return build_phase1_script() + build_phase2_script() + build_phase3_script()


def tokens_for_turn(calls: list[int], start: int, count: int) -> int:
    return sum(calls[start : start + count])


def run_three_phase_scenario(
    project_root: Path,
    skills_dir: Path,
    *,
    on_progress: Callable[[str], None] | None = None,
) -> dict:
    """Run full scenario; return metrics and paths for assertions."""

    def log(msg: str):
        if on_progress:
            on_progress(msg)

    monitor = ToolCallMonitor()
    llm = ScriptLLM(build_full_script())

    agent = Agent(
        llm=llm,
        skills=discover_skills(skills_dir=skills_dir),
        skills_dir=str(skills_dir),
        memory_enabled=False,
    )

    prompts_phase1 = [
        "帮我看看 src/auth/login.py 这个新文件，它大概是什么结构？我想找找有没有漏洞。",
        "再帮我看看 src/payment/stripe.py，我想知道这个新对接的模块里有哪些核心类和函数。",
        "还有 src/utils/logger.py，同样帮我过一下它的结构。",
    ]

    log("=== 阶段一：高频 tree → outline 模式 ===")
    monitor.set_phase("1")
    phase1_token_slices: list[int] = []
    call_offset = 0

    for i, prompt in enumerate(prompts_phase1, start=1):
        monitor.begin_user_turn()
        log(f"  用户轮次 {i}: {prompt[:40]}...")
        agent.chat(prompt, on_tool=monitor.callback)
        phase1_token_slices.append(
            tokens_for_turn(llm.prompt_tokens_per_call, call_offset, 3)
        )
        call_offset += 3

    log("=== 阶段二：触发 save_skill 沉淀 ===")
    monitor.set_phase("2")
    monitor.begin_user_turn()
    phase2_prompt = (
        "我发现你每次看新文件都是先跑 tree 再跑 outline，这样一轮轮调用太慢了，"
        "而且每次都要多花 Token 听我解释。你能优化一下吗？"
    )
    call_offset_before_p2 = call_offset
    agent.chat(phase2_prompt, on_tool=monitor.callback)
    phase2_tokens = tokens_for_turn(
        llm.prompt_tokens_per_call, call_offset_before_p2, 2
    )
    call_offset += 2

    skill_path = skills_dir / f"{SKILL_NAME}.md"
    if not skill_path.exists():
        raise AssertionError(f"阶段二未写入 skill 文件: {skill_path}")

    log("=== 阶段三：新 Session，验证 load_skill ===")
    monitor.set_phase("3")

    agent.reset()
    agent.skills = discover_skills(skills_dir=skills_dir)
    agent._rebuild_system()

    llm.reset(build_phase3_script())
    monitor.begin_user_turn()
    phase3_prompt = "帮我分析一下刚下载的 src/database/models.py 的结构。"
    agent.chat(phase3_prompt, on_tool=monitor.callback)
    phase3_tokens = sum(llm.prompt_tokens_per_call)

    return {
        "monitor": monitor,
        "skill_path": skill_path,
        "skills_dir": skills_dir,
        "project_root": project_root,
        "phase1_token_slices": phase1_token_slices,
        "phase1_last_turn_tokens": phase1_token_slices[-1] if phase1_token_slices else 0,
        "phase2_tokens": phase2_tokens,
        "phase3_tokens": phase3_tokens,
        "phase1_tree_outline_llm_calls_per_file": 2,
        "phase3_tree_outline_llm_calls": 1,
        "agent": agent,
        "llm": llm,
    }
