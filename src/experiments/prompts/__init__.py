"""Prompt templates used by GridGuard experiment backends."""

from importlib.resources import files


def load_prompt(filename: str) -> str:
    return files(__package__).joinpath(filename).read_text(encoding="utf-8")


MARKET_AGENT_PROMPT = load_prompt("market_agent.txt")
JSON_ONLY_SYSTEM_PROMPT = load_prompt("json_only_system.txt").strip()
INTERNLM_SYSTEM_PROMPT = load_prompt("internlm_system.txt").strip()

__all__ = [
    "INTERNLM_SYSTEM_PROMPT",
    "JSON_ONLY_SYSTEM_PROMPT",
    "MARKET_AGENT_PROMPT",
    "load_prompt",
]
