"""Interactive REPL - the user-facing terminal interface."""

import sys
import os
import argparse
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from prompt_toolkit import prompt as pt_prompt
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings

from .agent import Agent
from .llm import LLM, LiteLLM
from .config import Config
from .session import save_session, load_session, list_sessions
from .skills import discover_skills
from . import __version__

console = Console()


def _parse_args():
    p = argparse.ArgumentParser(
        prog="hermescoder",
        description="Minimal AI coding agent. Works with any OpenAI-compatible LLM.",
    )
    p.add_argument("-m", "--model", help="Model name (default: $HERMESCODER_MODEL or gpt-4o)")
    p.add_argument("--base-url", help="API base URL (default: $OPENAI_BASE_URL)")
    p.add_argument("--api-key", help="API key (default: $OPENAI_API_KEY)")
    p.add_argument("-p", "--prompt", help="One-shot prompt (non-interactive mode)")
    p.add_argument("-r", "--resume", metavar="ID", help="Resume a saved session")
    p.add_argument("-v", "--version", action="version", version=f"%(prog)s {__version__}")
    return p.parse_args()


def main():
    args = _parse_args()
    config = Config.from_env()

    # CLI args override env vars
    if args.model:
        config.model = args.model
    if args.base_url:
        config.base_url = args.base_url
    if args.api_key:
        config.api_key = args.api_key

    if not config.api_key:
        console.print("[red bold]No API key found.[/]")
        console.print(
            "Set one of: OPENAI_API_KEY, DEEPSEEK_API_KEY, or HERMESCODER_API_KEY\n"
            "\nExamples:\n"
            "  # OpenAI\n"
            "  export OPENAI_API_KEY=sk-...\n"
            "\n"
            "  # DeepSeek\n"
            "  export OPENAI_API_KEY=sk-... OPENAI_BASE_URL=https://api.deepseek.com\n"
            "\n"
            "  # Ollama (local)\n"
            "  export OPENAI_API_KEY=ollama OPENAI_BASE_URL=http://localhost:11434/v1 HERMESCODER_MODEL=qwen2.5-coder\n"
        )
        sys.exit(1)

    llm_cls = LiteLLM if config.provider == "litellm" else LLM
    llm = llm_cls(
        model=config.model,
        api_key=config.api_key,
        base_url=config.base_url,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )
    skills = discover_skills(
        skills_dir=Path(config.skills_dir) if config.skills_dir else None
    )
    agent = Agent(
        llm=llm,
        skills=skills,
        max_context_tokens=config.max_context_tokens,
        memory_enabled=config.memory_enabled,
        memory_dir=config.memory_dir,
        memory_char_limit=config.memory_char_limit,
        user_char_limit=config.user_char_limit,
        memory_auto_sync=config.memory_auto_sync,
        memory_auto_persist=config.memory_auto_persist,
        skills_dir=config.skills_dir,
        skill_save_enabled=config.skill_save_enabled,
    )

    # resume saved session
    if args.resume:
        loaded = load_session(args.resume)
        if loaded:
            agent.messages, loaded_model = loaded
            # restore the model from the saved session unless overridden by CLI
            if not args.model:
                agent.llm.model = loaded_model
                config.model = loaded_model
            console.print(f"[green]Resumed session: {args.resume} (model: {agent.llm.model})[/green]")
        else:
            console.print(f"[red]Session '{args.resume}' not found.[/red]")
            sys.exit(1)

    # one-shot mode
    if args.prompt:
        try:
            _run_once(agent, args.prompt)
        finally:
            agent.shutdown_memory()
        return

    try:
        _repl(agent, config)
    finally:
        agent.shutdown_memory()


def _run_once(agent: Agent, prompt: str):
    """Non-interactive: run one prompt and exit."""
    def on_token(tok):
        print(tok, end="", flush=True)

    def on_tool(name, kwargs):
        console.print(f"\n[dim]> {name}({_brief(kwargs)})[/dim]")

    agent.chat(prompt, on_token=on_token, on_tool=on_tool)
    print()


def _repl(agent: Agent, config: Config):
    """Interactive read-eval-print loop."""
    console.print(Panel(
        f"[bold]Hermescoder[/bold] v{__version__}\n"
        f"Model: [cyan]{config.model}[/cyan]"
        + (f"  Base: [dim]{config.base_url}[/dim]" if config.base_url else "")
        + "\nType [bold]/help[/bold] for commands, [bold]Ctrl+C[/bold] to cancel, [bold]quit[/bold] to exit.",
        border_style="blue",
    ))

    hist_path = os.path.expanduser("~/.hermescoder_history")
    history = FileHistory(hist_path)

    # Enter submits, Escape+Enter inserts a newline (for pasting code blocks etc.)
    kb = KeyBindings()

    @kb.add("enter")
    def _submit(event):
        event.current_buffer.validate_and_handle()

    @kb.add("escape", "enter")
    def _newline(event):
        event.current_buffer.insert_text("\n")

    while True:
        try:
            user_input = pt_prompt(
                "You > ",
                history=history,
                multiline=True,
                key_bindings=kb,
                prompt_continuation="...  ",
            ).strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nBye!")
            break

        if not user_input:
            continue

        # built-in commands
        if user_input.lower() in ("quit", "exit", "/quit", "/exit"):
            break
        if user_input == "/help":
            _show_help()
            continue
        if user_input == "/reset":
            agent.reset()
            console.print("[yellow]Conversation reset.[/yellow]")
            continue
        if user_input == "/tokens":
            p = agent.llm.total_prompt_tokens
            c = agent.llm.total_completion_tokens
            line = f"Tokens: [cyan]{p}[/cyan] prompt + [cyan]{c}[/cyan] completion = [bold]{p+c}[/bold] total"
            cost = agent.llm.estimated_cost
            if cost is not None:
                line += f"  (~${cost:.4f})"
            console.print(line)
            continue
        if user_input == "/model" or user_input.startswith("/model "):
            new_model = user_input[7:].strip() if user_input.startswith("/model ") else ""
            if new_model:
                agent.llm.model = new_model
                config.model = new_model
                console.print(f"Switched to [cyan]{new_model}[/cyan]")
            else:
                console.print(f"Current model: [cyan]{config.model}[/cyan]")
            continue
        if user_input == "/compact":
            from .context import estimate_tokens
            before = estimate_tokens(agent.messages)
            compressed = agent.context.maybe_compress(
                agent.messages, agent.llm, memory_manager=agent.memory
            )
            after = estimate_tokens(agent.messages)
            if compressed:
                console.print(f"[green]Compressed: {before} → {after} tokens ({len(agent.messages)} messages)[/green]")
            else:
                console.print(f"[dim]Nothing to compress ({before} tokens, {len(agent.messages)} messages)[/dim]")
            continue
        if user_input == "/save":
            sid = save_session(agent.messages, config.model)
            console.print(f"[green]Session saved: {sid}[/green]")
            console.print(f"Resume with: HERMESCODER -r {sid}")
            continue
        if user_input == "/diff":
            from .tools.edit import _changed_files
            if not _changed_files:
                console.print("[dim]No files modified this session.[/dim]")
            else:
                console.print(f"[bold]Files modified this session ({len(_changed_files)}):[/bold]")
                for f in sorted(_changed_files):
                    console.print(f"  [cyan]{f}[/cyan]")
            continue
        if user_input == "/sessions":
            sessions = list_sessions()
            if not sessions:
                console.print("[dim]No saved sessions.[/dim]")
            else:
                for s in sessions:
                    console.print(f"  [cyan]{s['id']}[/cyan] ({s['model']}, {s['saved_at']}) {s['preview']}")
            continue
        if user_input == "/skills" or user_input == "/skills reload":
            if user_input == "/skills reload":
                count = agent.skills.reload()
                agent._rebuild_system()
                console.print(f"[green]Reloaded {count} skill(s) from disk.[/green]")
            skills_dir = agent.skills.skills_dir
            console.print(f"[dim]Skills directory: {skills_dir}[/dim]")
            if len(agent.skills) == 0:
                console.print("[dim]No skills found.[/dim]")
            else:
                console.print(f"[bold]Available skills ({len(agent.skills)}):[/bold]")
                for s in agent.skills.all():
                    loaded = " [green](loaded)[/green]" if s.name in agent.loaded_skills else ""
                    console.print(f"  [cyan]{s.name}[/cyan]{loaded}: {s.description}")
                    console.print(f"    [dim]{s.path}[/dim]")
            continue
        if user_input == "/memory reload":
            if agent.reload_memory_snapshot():
                console.print("[green]Memory snapshot reloaded into system prompt.[/green]")
            else:
                console.print("[dim]Memory not available or store not initialized.[/dim]")
            continue
        if user_input == "/memory":
            _show_memory(agent)
            continue

        # call the agent
        streamed: list[str] = []

        def on_token(tok):
            streamed.append(tok)
            print(tok, end="", flush=True)

        def on_tool(name, kwargs):
            console.print(f"\n[dim]> {name}({_brief(kwargs)})[/dim]")

        try:
            response = agent.chat(user_input, on_token=on_token, on_tool=on_tool)
            if streamed:
                print()  # newline after streamed tokens
            else:
                # response wasn't streamed (came after tool calls)
                console.print(Markdown(response))
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted.[/yellow]")
        except Exception as e:
            console.print(f"\n[red]Error: {e}[/red]")


def _show_help():
    console.print(Panel(
        "[bold]Commands:[/bold]\n"
        "  /help          Show this help\n"
        "  /reset         Clear conversation history\n"
        "  /model         Show current model\n"
        "  /model <name>  Switch model mid-conversation\n"
        "  /tokens        Show token usage\n"
        "  /compact       Compress conversation context\n"
        "  /diff          Show files modified this session\n"
        "  /save          Save session to disk\n"
        "  /sessions      List saved sessions\n"
        "  /skills        List available skills\n"
        "  /skills reload Reload skills from disk\n"
        "  /memory        Show persistent memory (snapshot vs live)\n"
        "  /memory reload Refresh frozen snapshot into system prompt\n"
        "  quit           Exit HERMESCODER\n"
        "\n"
        "[bold]Input:[/bold]\n"
        "  Enter          Submit message\n"
        "  Esc+Enter      Insert newline (for pasting code)",
        title="HERMESCODER Help",
        border_style="dim",
    ))


def _brief(kwargs: dict, maxlen: int = 80) -> str:
    s = ", ".join(f"{k}={repr(v)[:40]}" for k, v in kwargs.items())
    return s[:maxlen] + ("..." if len(s) > maxlen else "")


def _show_memory(agent: Agent):
    builtin = agent.memory.get_builtin()
    if not agent.memory.enabled:
        console.print("[dim]Memory is disabled (HERMESCODER_MEMORY_ENABLED=0).[/dim]")
        return
    if builtin is None or not hasattr(builtin, "store") or builtin.store is None:
        console.print("[dim]Memory store not initialized.[/dim]")
        return

    store = builtin.store
    usage = store.char_usage()
    snapshot = store.render_snapshot() or "(empty)"
    live = store.render_live() or "(empty)"
    drift_hint = ""
    if snapshot.strip() != live.strip():
        drift_hint = (
            "\n[yellow]Live disk differs from session snapshot. "
            "Run /memory reload to inject updates into the system prompt.[/yellow]"
        )
    console.print(Panel(
        f"[bold]Memory directory[/bold]\n  {store.memory_dir}\n\n"
        f"[bold]MEMORY.md[/bold]  {usage['memory']['used']}/{usage['memory']['limit']} chars (live)\n"
        f"  {store.memory_path}\n\n"
        f"[bold]USER.md[/bold]  {usage['user']['used']}/{usage['user']['limit']} chars (live)\n"
        f"  {store.user_path}\n\n"
        f"[bold]Snapshot[/bold] (frozen for this session's system prompt)\n{snapshot}\n\n"
        f"[bold]Live[/bold] (current on disk)\n{live}"
        f"{drift_hint}",
        title="Persistent Memory",
        border_style="cyan",
    ))
