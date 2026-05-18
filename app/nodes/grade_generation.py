"""grade_generation node — Self-RAG's self-reflection step.

Two checks:
  1. Is the generation grounded in the docs (no hallucination)?
  2. Does it actually address the user's question?

The router uses these flags to decide: end, regenerate, or rewrite-and-research.
"""
from __future__ import annotations

import asyncio

from app.core.errors import ErrorCode
from app.core.guards import node_guard
from app.core.llm import (
    ANSWER_PROMPT,
    GROUNDEDNESS_PROMPT,
    AnswerUsefulness,
    Groundedness,
    get_llm,
)
from app.core.state import GraphState

NODE_NAME = "grade_generation"


@node_guard(NODE_NAME, error_code_on_failure=ErrorCode.LLM_FAILURE)
async def grade_generation(state: GraphState) -> dict:
    question = state["question"]
    generation = state.get("generation") or ""
    documents = state.get("documents") or []

    if not generation:
        return {
            "answer_is_grounded": False,
            "answer_addresses_question": False,
        }

    context = "\n\n---\n\n".join(d.page_content for d in documents)

    grounded_chain = GROUNDEDNESS_PROMPT | get_llm().with_structured_output(Groundedness)
    answer_chain = ANSWER_PROMPT | get_llm().with_structured_output(AnswerUsefulness)

    # Run both checks concurrently — they're independent
    grounded_res, answer_res = await asyncio.gather(
        grounded_chain.ainvoke({"documents": context, "generation": generation}),
        answer_chain.ainvoke({"question": question, "generation": generation}),
    )

    return {
        "answer_is_grounded": grounded_res.binary_score.lower().strip() == "yes",
        "answer_addresses_question": answer_res.binary_score.lower().strip() == "yes",
    }
