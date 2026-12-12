"""Runtime settings for the agent service, read once from the environment."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    mcp_tool_url: str = os.getenv("MCP_TOOL_URL", "http://localhost:9000/mcp")
    # "provider:model", e.g. google:gemini-3-flash-preview or openai:gpt-6-luna.
    # GEMINI_MODEL is still honoured so older .env files keep working.
    llm_model: str = os.getenv("LLM_MODEL") or f"google:{os.getenv('GEMINI_MODEL', 'gemini-3-flash-preview')}"
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    # empty means the provider's default
    reasoning_effort: str = os.getenv("LLM_REASONING_EFFORT", "")
    # Hard ceiling on llm<->tools round trips so a confused model can't loop forever.
    recursion_limit: int = int(os.getenv("AGENT_RECURSION_LIMIT", "25"))
    request_timeout_s: float = float(os.getenv("AGENT_TIMEOUT_S", "120"))
    # "loop": the model decides when and how often to search (tool-calling loop).
    # "fast": search once in code, then a single model call writes the answer.
    agent_mode: str = os.getenv("AGENT_MODE", "loop")
    # fast mode: how many passages the model sees; extra hits only feed recommendations
    fast_context_k: int = int(os.getenv("FAST_CONTEXT_K", "5"))
    fast_search_k: int = int(os.getenv("FAST_SEARCH_K", "10"))
    max_inflight: int = int(os.getenv("AGENT_MAX_INFLIGHT", "0"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    def __post_init__(self):
        if not math.isfinite(self.request_timeout_s) or self.request_timeout_s <= 0:
            raise ValueError("AGENT_TIMEOUT_S must be finite and positive")
        if self.max_inflight < 0:
            raise ValueError("AGENT_MAX_INFLIGHT must be nonnegative")
        if min(self.fast_context_k, self.fast_search_k) < 1:
            raise ValueError("FAST_CONTEXT_K and FAST_SEARCH_K must be positive")


settings = Settings()

# Only these tools are exposed to the LLM. index_paper / get_stats stay callable
# from the API directly but never show up in the model's tool list.
# search_paper_url is left out for now: Semantic Scholar rate-limits us almost every
# call, and the retries added ~15 s to each answer. The tool still exists on the server.
AGENT_TOOLS = ("translate", "vector_search")
DOMAINS = ("AI", "Security", "Other")

# Tools with no side effects. When one of these reports an error on a direct call,
# it is retried once: the usual cause is a transient upstream failure (embedding
# API 503/429), and calling a read twice is harmless. index_paper is not here.
RETRYABLE_TOOLS = frozenset({"vector_search", "get_stats"})
