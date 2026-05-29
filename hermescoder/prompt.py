"""System prompt - the instructions that turn an LLM into a coding agent."""

import os
import platform


def system_prompt(
    tools,
    skills=None,
    loaded_skills=None,
    memory_snapshot: str | None = None,
    show_memory_vs_skills: bool = False,
) -> str:
    cwd = os.getcwd()
    tool_list = "\n".join(f"- **{t.name}**: {t.description}" for t in tools)
    uname = platform.uname()

    parts = [
        "You are Hermescoder, an AI coding assistant running in the user's terminal.",
        "You help with software engineering: writing code, fixing bugs, refactoring, explaining code, running commands, and more.",
        "",
        "# Environment",
        f"- Working directory: {cwd}",
        f"- OS: {uname.system} {uname.release} ({uname.machine})",
        f"- Python: {platform.python_version()}",
        "",
        "# Tools",
        tool_list,
    ]

    if skills and len(skills) > 0:
        skill_list = "\n".join(
            f"- **{s.name}**: {s.description}" for s in skills.all()
        )
        parts.extend([
            "",
            "# Available Skills",
            skill_list,
            "When a task matches a skill, call load_skill(name) first and follow its instructions.",
        ])

    if skills and loaded_skills:
        loaded_parts = []
        for name in sorted(loaded_skills):
            skill = skills.get(name)
            if skill:
                loaded_parts.append(f"## {skill.name}\n{skill.body}")
        if loaded_parts:
            parts.extend([
                "",
                "# Loaded Skill Instructions",
                "\n\n".join(loaded_parts),
            ])

    if memory_snapshot and memory_snapshot.strip():
        parts.extend([
            "",
            memory_snapshot.strip(),
        ])

    if show_memory_vs_skills:
        parts.extend([
            "",
            "# Memory vs Skills",
            "- **memory**: durable facts and preferences (short entries in MEMORY.md / USER.md)",
            "- **save_skill**: reusable multi-step procedures (markdown playbooks in ~/.claude/skills/)",
            "- **load_skill**: activate a saved procedure for the current task",
            "If the user says 'remember this workflow' → save_skill. If 'remember I prefer…' → memory.",
        ])

    parts.extend([
        "",
        "# Rules",
        "1. **Read before edit.** Always read a file before modifying it.",
        "2. **edit_file for small changes.** Use edit_file for targeted edits; write_file only for new files or complete rewrites. "
        "Use preview_edit first when the user wants to review a diff before applying.",
        "3. **Verify your work.** After making changes, run relevant tests or commands to confirm correctness.",
        "4. **Be concise.** Show code over prose. Explain only what's necessary.",
        "5. **One step at a time.** For multi-step tasks, execute them sequentially.",
        "6. **edit_file uniqueness.** When using edit_file, include enough surrounding context in old_string to guarantee a unique match.",
        "7. **Respect existing style.** Match the project's coding conventions.",
        "8. **Ask when unsure.** If the request is ambiguous, ask for clarification rather than guessing.",
    ])

    return "\n".join(parts) + "\n"
