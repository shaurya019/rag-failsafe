"""Central configuration.

Every limit a buggy graph could hit is defined here so it can't spin forever.
"""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM / vendor keys ------------------------------------------------
    openai_api_key: str = ""
    tavily_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    embed_model: str = "text-embedding-3-small"

    # --- Retrieval --------------------------------------------------------
    top_k: int = 4
    relevance_threshold: float = 0.5  # fraction of retrieved docs that must be "yes"

    # --- Retry policy -----------------------------------------------------
    # Each node may fail up to MAX_NODE_RETRIES times before we give up
    # on that node and route to safe_fallback.
    max_node_retries: int = 3

    # Self-RAG: how many times we'll regenerate if the answer isn't grounded
    max_generation_retries: int = 3
    # How many times we'll rewrite-and-research if docs keep coming back weak
    max_query_rewrites: int = 3

    # --- Timeouts (seconds) ----------------------------------------------
    # Per-node wall-clock budget. wait_for kills the coroutine if exceeded.
    node_timeout_s: float = 30.0
    llm_timeout_s: float = 25.0
    web_search_timeout_s: float = 15.0

    # --- Graph-level guardrail -------------------------------------------
    # LangGraph's built-in recursion limit. Counts every node visit.
    # This is the LAST line of defence against an infinite loop.
    graph_recursion_limit: int = 25


settings = Settings()
