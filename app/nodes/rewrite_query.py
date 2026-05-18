"""rewrite_query node — reformulates the question for better retrieval."""
from __future__ import annotations

from app.core.errors import ErrorCode
from app.core.guards import node_guard
from app.core.llm import REWRITE_PROMPT, get_llm
from app.core.state import GraphState

NODE_NAME = "rewrite_query"


@node_guard(NODE_NAME, error_code_on_failure=ErrorCode.LLM_FAILURE)
async def rewrite_query(state: GraphState) -> dict:
    question = state["question"]
    chain = REWRITE_PROMPT | get_llm()
    result = await chain.ainvoke({"question": question})

    rewritten = (result.content if hasattr(result, "content") else str(result)).strip()
    if not rewritten:
        rewritten = question  # safest fallback: keep the original

    return {
        "rewritten_question": rewritten,
        "rewrite_attempts": (state.get("rewrite_attempts") or 0) + 1,
    }
