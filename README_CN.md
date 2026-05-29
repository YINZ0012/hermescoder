# Hermescoder

[![PyPI](https://img.shields.io/pypi/v/hermescoder)](https://pypi.org/project/hermescoder/)
[![Python](https://img.shields.io/badge/python-3.10+-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://github.com/YINZ0012/hermescoder/actions/workflows/ci.yml/badge.svg)](https://github.com/YINZ0012/hermescoder/actions)

[English](README.md) | [中文](README_CN.md) | [Claude Code 源码深度导读（8 篇）](article/)

---

## 缘起：51 万行 TypeScript 剥皮后的骨架

2026 年 3 月，Anthropic 的 npm 包里意外残留了一个 `.map` 文件，导致 Claude Code 的全部源码泄露：**1,903 个文件，512,664 行 TypeScript**。我花了几周时间把它们全部硬啃了一遍，并整理成了 [8 篇源码深度导读](article/)。

在读源码的过程中，我一直在问自己一个问题：如果把企业级的 Feature Flag、产品外壳和各种胶水代码全部剥离，真正的核心 Agent 架构还剩什么？

答案是：大约 **3,100 行**纯 Python 代码。这就是 Hermescoder。

它不是 Claude Code 的高仿替代品，它是编程 Agent 领域的 [nanoGPT](https://github.com/karpathy/nanoGPT)。它足够精简，精简到你可以在一个下午彻底读懂它；它又足够硬核，完美复刻了顶级 Agent 的核心设计思想（流式工具并行、三层上下文压缩、Hermes 记忆沉淀）。你可以直接 fork 它，塞入你自己的想法。

---

## 核心实现：以 Claude Code 为骨，以 Hermes 为魂

Hermescoder 的核心精髓由两部分组成：

1. **Claude Code 经典的极简 Agent 循环** —— 不依赖任何重型 Agent 框架，回归最纯粹的 `while(true)` 与多线程工具并发执行。

2. **Hermes 风格的长效记忆机制（Hermes Memory）** —— 对标 Claude Code 内部的 `getMemoryFiles()` 管道，在会话中异步提取、动态固化项目规范，打破传统向量检索（Vector DB）易断章取义的局限。

---

## 核心架构对照与源码硬核拆解

Hermescoder 把 Claude Code 复杂的架构浓缩成了 **32 个**直观的 Python 文件。以下是核心模块的实现逻辑与关键源码：

### 1. 核心 Agent 循环 (`agent.py`)

拒绝使用任何重型的 Agent 框架。我们回归本质，用一个底层的 `while` 循环配合线程池实现流式工具的并行执行。

```python
# hermescoder/agent.py — chat() 核心循环摘要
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
            # 并行执行（对标 StreamingToolExecutor）
            results = self._exec_tools_parallel(resp.tool_calls, on_tool)
            for tc, result in zip(resp.tool_calls, results):
                self.messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

        self.context.maybe_compress(self.messages, self.llm, memory_manager=self.memory)

def _exec_tools_parallel(self, tool_calls, on_tool=None) -> list[str]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(self._exec_tool, tc) for tc in tool_calls]
        return [f.result() for f in futures]
```

### 2. 精准搜索替换编辑 (`tools/edit.py`)

大模型写全量文件既费 token 又容易幻觉。我们复刻了 Claude Code 的 `FileEditTool`，采用 **唯一锚点匹配 + unified diff 回显** 机制，确保代码修改的绝对精准。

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

### 3. 三层上下文压缩 (`context.py`)

当长对话快要撑爆 Context Window 时，Hermescoder 不做粗暴的硬截断，而是依次触发三层防御：**HISTORY_SNIP**（裁剪冗余工具输出）→ **Microcompact**（LLM 总结旧轮次）→ **CONTEXT_COLLAPSE**（硬折叠，只留摘要 + 最近消息）。

```python
# hermescoder/context.py
class ContextManager:
    def maybe_compress(self, messages, llm=None, memory_manager=None) -> bool:
        current = estimate_tokens(messages)

        # Layer 1: snip verbose tool outputs（对标 HISTORY_SNIP）
        if current > self._snip_at:
            if self._snip_tool_outputs(messages):
                current = estimate_tokens(messages)

        # Layer 2: LLM summarize old turns（对标 Microcompact）
        if current > self._summarize_at and len(messages) > 10:
            if self._summarize_old(messages, llm, keep_recent=8, memory_manager=memory_manager):
                current = estimate_tokens(messages)

        # Layer 3: hard collapse（对标 CONTEXT_COLLAPSE）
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

### 4. Hermes 跨会话记忆沉淀 (`memory/`)

对标 Claude Code 里的 `getMemoryFiles()`。在每轮对话结束或上下文压缩前，Agent 会触发判定，把重要的项目规范、用户偏好提炼并落盘到本地的 `MEMORY.md` 和 `USER.md` 中；会话启动时以 **frozen snapshot** 注入 system prompt。

```python
# hermescoder/memory/store.py — 启动时冻结快照
def load_from_disk(self) -> None:
    self.memory_entries = self._dedupe(self._read_file(self.memory_path))
    self.user_entries = self._dedupe(self._read_file(self.user_path))
    self._system_prompt_snapshot = {
        "memory": self._render_block("memory", self.memory_entries),
        "user": self._render_block("user", self.user_entries),
    }

# hermescoder/memory/builtin.py — 回合结束 sync_turn
def sync_turn(self, user_content: str, assistant_content: str, *, skip: bool = False) -> None:
    if skip or not self.auto_sync or not self.store or not self.llm:
        return
    prompt = f"{_EXTRACT_SYNC_PROMPT}\n\n[user]\n{user_content[:4000]}\n\n[assistant]\n{assistant_content[:4000]}"
    fact = self._llm_extract(prompt)
    if fact:
        self.store.add("memory", fact)
```

---

## 快速上手

### 安装

```bash
pip install hermescoder
# 可选：通过 LiteLLM 路由到各种闭源/本地模型
pip install 'hermescoder[litellm]'
```

### 极简调用

直接当作库集成到你自己的系统里（凭证从环境变量 / `.env` 自动读取，见 `Config.from_env()`）：

```python
from hermescoder import Agent, LLM, Config

config = Config.from_env()
llm = LLM(
    model=config.model,
    api_key=config.api_key,
    base_url=config.base_url,
)
agent = Agent(llm=llm)
response = agent.chat("重构当前目录下的 main.py，提取出抽象工厂类")
```

### 自定义扩展一个工具（仅需 15 行）

```python
from hermescoder.tools.base import Tool

class FetchTool(Tool):
    name = "fetch_url"
    description = "抓取一个 URL 的文本内容"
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

## 项目文件地图

```
hermescoder/
├── cli.py              # REPL 交互终端与斜杠命令处理
├── agent.py            # 核心 while(true) 循环与多线程工具分发
├── llm.py              # 流式 Client 封装与指数退避重试
├── context.py          # 三层上下文压缩算法实现
├── session.py          # 会话状态的序列化与冷启动恢复
├── prompt.py           # 动态 System Prompt 实时组装引擎
├── skills.py           # 运行时 Skill 热重载机制
├── memory/             # Hermes 风格长效记忆子系统
│   ├── store.py        # MEMORY.md / USER.md 的读写与 frozen snapshot
│   ├── builtin.py      # prefetch、sync_turn、on_pre_compress
│   └── manager.py      # MemoryProvider 扇出与安全过滤
└── tools/              # 核心原子工具集
    ├── edit.py         # 唯一锚点匹配的精确代码编辑器
    ├── bash.py         # 带有安全拦截门控的 Shell 执行器
    └── agent.py        # 子 Agent 隔离上下文运行时 (Sub-agent)
```

---

## 为什么要用 Hermescoder？

市面上的 Agent 框架已经足够多了，但它们往往被过度设计：

| 维度 | LangChain / AutoGPT 等 | Hermescoder |
|------|------------------------|-------------|
| 代码规模 | 数万行/数十万行重型封装 | 核心 ~3,100 行，一眼看穿 |
| 黑盒程度 | 嵌套多层 Abstract Class，极难魔改 | 面向过程与纯粹函数，毫无花头 |
| 记忆机制 | 粗暴的 Vector DB 语义检索（易断章取义） | 复刻 Claude Code 的声明式文档沉淀 |
| 核心定位 | 用于生产交付的商业框架 | 供开发者彻底剥离外壳、魔改核心的蓝图 |

如果你想研究顶级 Agent 的底层设计，或者想自己从零手写一个最适合自身业务的 AI 程序员，Hermescoder 是你最好的起点。

架构导读与阅读顺序：[article/00-index.md](article/00-index.md) · [READING_ORDER.md](article/READING_ORDER.md)

不接真实模型也能玩记忆 Demo：

```bash
python examples/demo_memory_precipitation.py
python examples/memory_vector_demo.py
```

---

## 许可证

基于 MIT License 开源。欢迎 Fork、提交 PR，或者基于它魔改出你自己的专属 AI 团队。

由 **[YINZ0012](https://github.com/YINZ0012)** 倾情维护。
