"""Typed graph state.

Everything a node reads or writes lives here. The retry counters live
here too so the graph itself is the source of truth for "have we tried
enough?"
"""
from __future__ import annotations

from typing import Annotated, Optional, TypedDict

from langchain_core.documents import Document

from app.core.errors import ErrorInfo


class GraphState(TypedDict, total=False):
    # --- Inputs ---
    question: str           # original user question
    rewritten_question: str # produced by rewrite_query node

    # --- Working memory ---
    documents: list[Document]
    generation: str
    used_web_search: bool

    # --- Self-RAG signals ---
    docs_are_relevant: bool
    answer_is_grounded: bool
    answer_addresses_question: bool

    # --- Retry bookkeeping (per-loop counters) ---
    # Incremented by routers — see graph.py
    generation_attempts: int
    rewrite_attempts: int

    # --- Per-node retry attempts (used by node_guard) ---
    # node_name -> attempt count
    node_attempts: dict[str, int]

    # --- Error state ---
    # If non-None, downstream routers must inspect this and decide
    # whether to retry the failing node, fall back, or end.
    error: Optional[ErrorInfo]

    # --- Trace ---
    trace_id: str
