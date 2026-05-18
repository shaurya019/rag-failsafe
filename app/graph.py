"""Graph assembly + routing.

This module is where the retry-3-then-end policy is actually enforced
at the *graph* level. Each conditional router asks two questions:
  1. Did this node fail? (state["error"] populated) -> route to retry or fallback
  2. Are the Self-RAG / Corrective-RAG signals telling us to loop?
     -> only if we haven't blown the per-loop budget
"""
from __future__ import annotations

from langgraph.graph import END, StateGraph

from app.core.config import settings
from app.core.errors import ErrorCode
from app.core.state import GraphState
from app.nodes.generate import generate
from app.nodes.grade_docs import grade_docs
from app.nodes.grade_generation import grade_generation
from app.nodes.retrieve import retrieve
from app.nodes.rewrite_query import rewrite_query
from app.nodes.safe_fallback import safe_fallback
from app.nodes.web_search import web_search


# --- Conditional routers -------------------------------------------------
#
# Routers are pure functions over state -> next-node-name. They are the
# single place where "did this fail too many times?" decisions are made.

# Errors that the graph should NOT try to retry — they're permanent.
TERMINAL_ERRORS = {
    ErrorCode.EMPTY_QUERY,
    ErrorCode.RETRY_BUDGET_EXHAUSTED,
}


def _has_unrecoverable_error(state: GraphState) -> bool:
    err = state.get("error")
    return err is not None and err.code in TERMINAL_ERRORS


def route_after_retrieve(state: GraphState) -> str:
    """After retrieve: handle errors, otherwise grade."""
    err = state.get("error")
    if err is not None:
        if err.code in TERMINAL_ERRORS:
            return "safe_fallback"
        # Transient error — node_guard already counted the attempt.
        # If we still have budget, retry retrieve. Otherwise fall back.
        if (state.get("node_attempts") or {}).get("retrieve", 0) < settings.max_node_retries:
            return "retrieve"
        return "safe_fallback"
    return "grade_docs"


def route_after_grade_docs(state: GraphState) -> str:
    """Corrective-RAG router:
       - docs good?     -> generate
       - docs weak?     -> rewrite (if we still have rewrite budget)
       - graded failed? -> retry or fallback
    """
    err = state.get("error")
    if err is not None:
        if err.code in TERMINAL_ERRORS:
            return "safe_fallback"
        if (state.get("node_attempts") or {}).get("grade_docs", 0) < settings.max_node_retries:
            return "grade_docs"
        return "safe_fallback"

    if state.get("docs_are_relevant"):
        return "generate"

    # Docs are weak. Have we already rewritten too many times?
    if (state.get("rewrite_attempts") or 0) >= settings.max_query_rewrites:
        # Give up on improving retrieval. Generate with what we have.
        return "generate"
    return "rewrite_query"


def route_after_rewrite(state: GraphState) -> str:
    err = state.get("error")
    if err is not None:
        if err.code in TERMINAL_ERRORS:
            return "safe_fallback"
        if (state.get("node_attempts") or {}).get("rewrite_query", 0) < settings.max_node_retries:
            return "rewrite_query"
        return "safe_fallback"
    return "web_search"


def route_after_web_search(state: GraphState) -> str:
    err = state.get("error")
    if err is not None:
        if err.code in TERMINAL_ERRORS:
            return "safe_fallback"
        if (state.get("node_attempts") or {}).get("web_search", 0) < settings.max_node_retries:
            return "web_search"
        # Web search keeps failing — try generating with whatever we already have.
        # If there's nothing, the generate node will produce "I don't know".
        return "generate"
    return "generate"


def route_after_generate(state: GraphState) -> str:
    err = state.get("error")
    if err is not None:
        if err.code in TERMINAL_ERRORS:
            return "safe_fallback"
        if (state.get("node_attempts") or {}).get("generate", 0) < settings.max_node_retries:
            return "generate"
        return "safe_fallback"
    return "grade_generation"


def route_after_grade_generation(state: GraphState) -> str:
    """Self-RAG router:
       - grounded AND addresses question -> END (success)
       - not grounded                    -> regenerate (if budget)
       - addresses but ungrounded? same as not grounded — regenerate
       - grounded but doesn't address Q  -> rewrite the query and try again
       - graded itself failed            -> retry or fallback
    """
    err = state.get("error")
    if err is not None:
        if err.code in TERMINAL_ERRORS:
            return "safe_fallback"
        if (state.get("node_attempts") or {}).get("grade_generation", 0) < settings.max_node_retries:
            return "grade_generation"
        # If grading itself keeps failing, accept the generation we have.
        return END

    grounded = state.get("answer_is_grounded", False)
    addresses = state.get("answer_addresses_question", False)
    gen_attempts = state.get("generation_attempts") or 0
    rewrite_attempts = state.get("rewrite_attempts") or 0

    if grounded and addresses:
        return END

    if not grounded:
        # Hallucinated. Try generating again, up to budget.
        if gen_attempts < settings.max_generation_retries:
            return "generate"
        return "safe_fallback"

    # Grounded but doesn't address the question — improve retrieval.
    if rewrite_attempts < settings.max_query_rewrites:
        return "rewrite_query"

    # Out of options — return what we have rather than spinning forever.
    return END


# --- Graph builder -------------------------------------------------------

def build_graph():
    builder = StateGraph(GraphState)

    builder.add_node("retrieve", retrieve)
    builder.add_node("grade_docs", grade_docs)
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("web_search", web_search)
    builder.add_node("generate", generate)
    builder.add_node("grade_generation", grade_generation)
    builder.add_node("safe_fallback", safe_fallback)

    builder.set_entry_point("retrieve")

    builder.add_conditional_edges("retrieve", route_after_retrieve, {
        "retrieve": "retrieve",
        "grade_docs": "grade_docs",
        "safe_fallback": "safe_fallback",
    })

    builder.add_conditional_edges("grade_docs", route_after_grade_docs, {
        "grade_docs": "grade_docs",
        "generate": "generate",
        "rewrite_query": "rewrite_query",
        "safe_fallback": "safe_fallback",
    })

    builder.add_conditional_edges("rewrite_query", route_after_rewrite, {
        "rewrite_query": "rewrite_query",
        "web_search": "web_search",
        "safe_fallback": "safe_fallback",
    })

    builder.add_conditional_edges("web_search", route_after_web_search, {
        "web_search": "web_search",
        "generate": "generate",
        "safe_fallback": "safe_fallback",
    })

    builder.add_conditional_edges("generate", route_after_generate, {
        "generate": "generate",
        "grade_generation": "grade_generation",
        "safe_fallback": "safe_fallback",
    })

    builder.add_conditional_edges("grade_generation", route_after_grade_generation, {
        "grade_generation": "grade_generation",
        "generate": "generate",
        "rewrite_query": "rewrite_query",
        "safe_fallback": "safe_fallback",
        END: END,
    })

    builder.add_edge("safe_fallback", END)

    return builder.compile()


# Singleton compiled graph
_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph
