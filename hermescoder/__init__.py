"""Hermescoder - Minimal AI coding agent with Hermes-style memory."""

__version__ = "0.1.0"

from hermescoder.agent import Agent
from hermescoder.llm import LLM
from hermescoder.config import Config
from hermescoder.tools import ALL_TOOLS
from hermescoder.memory import MemoryManager, MemoryProvider

__all__ = ["Agent", "LLM", "Config", "ALL_TOOLS", "MemoryManager", "MemoryProvider", "__version__"]
