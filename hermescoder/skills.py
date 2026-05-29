"""Skill discovery - reusable task templates from ~/.claude/skills/*.md.

Inspired by Claude Code's skill system: declarative .md files with YAML
frontmatter, discovered at startup and loaded on demand via load_skill.
"""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .memory.store import scan_memory_content

_SAFE_SKILL_NAME_RE = re.compile(r"[^a-z0-9-]+")


@dataclass
class Skill:
    name: str
    description: str
    path: Path
    body: str


class SkillRegistry:
    """In-memory catalog of discovered skills."""

    def __init__(self, skills: dict[str, Skill] | None = None, skills_dir: Path | None = None):
        self._skills = skills or {}
        self.skills_dir = skills_dir or resolve_skills_dir()

    def all(self) -> list[Skill]:
        return sorted(self._skills.values(), key=lambda s: s.name)

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    def names(self) -> list[str]:
        return sorted(self._skills.keys())

    def __len__(self) -> int:
        return len(self._skills)

    def reload(self) -> int:
        """Re-scan skills_dir from disk. Returns number of skills loaded."""
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        skills: dict[str, Skill] = {}
        for path in sorted(self.skills_dir.glob("*.md")):
            skill = parse_skill_file(path)
            if skill and skill.name not in skills:
                skills[skill.name] = skill
        self._skills = skills
        return len(self._skills)

    def save(
        self,
        action: str,
        name: str,
        description: str = "",
        content: str = "",
        old_text: str = "",
    ) -> dict[str, Any]:
        """Create, update, or append a skill file on disk."""
        safe_name = sanitize_skill_name(name)
        if not safe_name:
            return {"success": False, "error": f"Invalid skill name '{name}'."}

        text = (content or "").strip()
        if action in ("create", "update", "append") and not text:
            return {"success": False, "error": "content is required."}

        scan_error = scan_memory_content(text)
        if scan_error:
            return {"success": False, "error": scan_error}

        self.skills_dir.mkdir(parents=True, exist_ok=True)
        path = (self.skills_dir / f"{safe_name}.md").resolve()
        root = self.skills_dir.resolve()
        if root != path.parent:
            return {"success": False, "error": "Invalid skill path."}

        exists = path.exists()
        existing = self.get(safe_name) or (parse_skill_file(path) if exists else None)

        if action == "create":
            if exists:
                return {"success": False, "error": f"Skill '{safe_name}' already exists. Use update or append."}
            desc = description.strip() or safe_name
            body = text
        elif action == "update":
            if not exists and existing is None:
                return {"success": False, "error": f"Skill '{safe_name}' not found. Use create first."}
            current = existing or parse_skill_file(path)
            if current and old_text.strip() and old_text not in current.body:
                return {"success": False, "error": f"old_text not found in skill '{safe_name}'."}
            desc = description.strip() or (current.description if current else safe_name)
            body = text
        elif action == "append":
            if not exists and existing is None:
                desc = description.strip() or safe_name
                body = text
            else:
                current = existing or parse_skill_file(path)
                desc = description.strip() or (current.description if current else safe_name)
                prior = current.body.strip() if current else ""
                body = f"{prior}\n\n{text}".strip() if prior else text
        else:
            return {"success": False, "error": f"Unknown action '{action}'."}

        file_text = render_skill_file(safe_name, desc, body)
        _atomic_write(path, file_text)
        self.reload()
        skill = self.get(safe_name)
        return {
            "success": True,
            "action": action,
            "name": safe_name,
            "path": str(path),
            "skill_count": len(self._skills),
            "description": skill.description if skill else desc,
        }


def resolve_skills_dir(override: str | Path | None = None) -> Path:
    """Resolve skills directory (~/.claude/skills by default)."""
    if override:
        return Path(os.path.expanduser(str(override))).resolve()
    env_dir = os.getenv("HERMESCODER_SKILLS_DIR")
    if env_dir:
        return Path(os.path.expanduser(env_dir)).resolve()
    return Path.home() / ".claude" / "skills"


def sanitize_skill_name(name: str) -> str | None:
    """Return safe skill name or None if invalid."""
    raw = name.strip()
    if not raw or ".." in raw or "/" in raw or "\\" in raw:
        return None
    cleaned = _SAFE_SKILL_NAME_RE.sub("-", raw.lower()).strip("-")
    if not cleaned or cleaned in (".", ".."):
        return None
    if not re.fullmatch(r"[a-z0-9-]+", cleaned):
        return None
    return cleaned


def render_skill_file(name: str, description: str, body: str) -> str:
    """Render a skill markdown file with YAML frontmatter."""
    desc = description.replace('"', "'")
    return f"---\nname: {name}\ndescription: {desc}\n---\n\n{body.strip()}\n"


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse simple YAML frontmatter (key: value lines only)."""
    if not text.startswith("---"):
        return {}, text

    end = text.find("\n---", 3)
    if end == -1:
        return {}, text

    meta: dict[str, str] = {}
    for line in text[3:end].strip().splitlines():
        if ":" in line:
            key, _, val = line.partition(":")
            meta[key.strip()] = val.strip().strip('"').strip("'")

    body = text[end + 4:].lstrip("\n")
    return meta, body


def parse_skill_file(path: Path) -> Skill | None:
    """Parse a skill .md file into a Skill object."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    meta, body = _parse_frontmatter(text)
    name = meta.get("name") or path.stem
    description = meta.get("description") or _first_line(body) or name
    return Skill(name=name, description=description, path=path, body=body.strip())


def _first_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip().lstrip("#").strip()
        if stripped:
            return stripped
    return ""


def discover_skills(skills_dir: Path | None = None) -> SkillRegistry:
    """Scan ~/.claude/skills/*.md and return a SkillRegistry."""
    directory = skills_dir if skills_dir is not None else resolve_skills_dir()
    registry = SkillRegistry(skills_dir=directory)
    if directory.is_dir():
        registry.reload()
    return registry
