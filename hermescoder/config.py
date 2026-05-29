"""Configuration - env vars and defaults."""

import os
from dataclasses import dataclass
from pathlib import Path


def _find_dotenv() -> Path | None:
    """Locate .env: cwd walk, then package parent dirs (up to 4 levels)."""
    seen: set[Path] = set()
    candidates: list[Path] = []

    cur = Path.cwd().resolve()
    home = Path.home().resolve()
    while cur != home and cur != cur.parent:
        candidates.append(cur / ".env")
        cur = cur.parent

    pkg_root = Path(__file__).resolve().parent
    for _ in range(5):
        candidates.append(pkg_root / ".env")
        if pkg_root.parent == pkg_root:
            break
        pkg_root = pkg_root.parent

    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            return resolved
    return None


def _load_dotenv():
    """Load .env from cwd or project tree. No-op if python-dotenv missing."""
    try:
        from dotenv import load_dotenv

        env_path = _find_dotenv()
        if env_path is None:
            return
        # Strip UTF-8 BOM so keys like OPENAI_API_KEY parse correctly on Windows.
        raw = env_path.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            text = raw[3:].decode("utf-8")
            load_dotenv(stream=__import__("io").StringIO(text), override=True)
        else:
            load_dotenv(env_path, override=True)
    except ImportError:
        pass  # python-dotenv not installed, silently skip
    except OSError:
        pass


@dataclass
class Config:
    model: str = "gpt-4o"
    api_key: str = ""
    base_url: str | None = None
    max_tokens: int = 4096
    temperature: float = 0.0
    max_context_tokens: int = 128_000
    provider: str = "openai"
    memory_enabled: bool = True
    memory_dir: str | None = None
    memory_char_limit: int = 2200
    user_char_limit: int = 1375
    memory_auto_sync: bool = True
    memory_auto_persist: bool = False
    skills_dir: str | None = None
    skill_save_enabled: bool = True

    @classmethod
    def from_env(cls) -> "Config":
        # load .env if present (won't override existing env vars)
        _load_dotenv()
        # pick up common env vars automatically
        api_key = (
            os.getenv("HERMESCODER_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("DEEPSEEK_API_KEY")
            or ""
        )
        return cls(
            model=os.getenv("HERMESCODER_MODEL", "gpt-4o"),
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL") or os.getenv("HERMESCODER_BASE_URL"),
            max_tokens=int(os.getenv("HERMESCODER_MAX_TOKENS", "4096")),
            temperature=float(os.getenv("HERMESCODER_TEMPERATURE", "0")),
            max_context_tokens=int(os.getenv("HERMESCODER_MAX_CONTEXT", "128000")),
            provider=os.getenv("HERMESCODER_PROVIDER", "openai"),
            memory_enabled=os.getenv("HERMESCODER_MEMORY_ENABLED", "1") not in ("0", "false", "False"),
            memory_dir=os.getenv("HERMESCODER_MEMORY_DIR") or None,
            memory_char_limit=int(os.getenv("HERMESCODER_MEMORY_CHAR_LIMIT", "2200")),
            user_char_limit=int(os.getenv("HERMESCODER_USER_CHAR_LIMIT", "1375")),
            memory_auto_sync=os.getenv("HERMESCODER_MEMORY_AUTO_SYNC", "1") not in ("0", "false", "False"),
            memory_auto_persist=os.getenv("HERMESCODER_MEMORY_AUTO_PERSIST", "0") in ("1", "true", "True"),
            skills_dir=os.getenv("HERMESCODER_SKILLS_DIR") or None,
            skill_save_enabled=os.getenv("HERMESCODER_SKILL_SAVE_ENABLED", "1") not in ("0", "false", "False"),
        )
