"""generate node — synthesizes the answer from retrieved/web context."""
from __future__ import annotations

from app.core.errors import ErrorCode
from app.core.guards import node_guard
from app.core.llm import GENERATE_PROMPT, get_llm
from app.core.state import GraphState

NODE_NAME = "generate"


@node_guard(NODE_NAME, error_code_on_failure=ErrorCode.LLM_FAILURE)
async def generate(state: GraphState) -> dict:
    question = state["question"]
    documents = state.get("documents") or []

    context = "\n\n---\n\n".join(doc.page_content for doc in documents)
    chain = GENERATE_PROMPT | get_llm()
    result = await chain.ainvoke({"context": context, "question": question})

    generation = result.content if hasattr(result, "content") else str(result)

    return {
        "generation": generation,
        "generation_attempts": (state.get("generation_attempts") or 0) + 1,
    }
