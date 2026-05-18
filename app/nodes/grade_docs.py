"""grade_docs node — the Corrective-RAG document grader.

For each retrieved doc we ask the LLM: 'is this relevant to the question?'
We keep the 'yes' docs. If too few are relevant, state["docs_are_relevant"]
becomes False and the router will trigger rewrite + web search.
"""
from __future__ import annotations

import asyncio

from app.core.config import settings
from app.core.errors import ErrorCode
from app.core.guards import node_guard
from app.core.llm import DOC_GRADER_PROMPT, DocRelevance, get_llm
from app.core.state import GraphState

NODE_NAME = "grade_docs"


@node_guard(NODE_NAME, error_code_on_failure=ErrorCode.LLM_FAILURE)
async def grade_docs(state: GraphState) -> dict:
    question = state.get("rewritten_question") or state["question"]
    documents = state.get("documents") or []

    if not documents:
        # Nothing to grade. Mark as not-relevant so the router sends us to web search.
        return {"documents": [], "docs_are_relevant": False}

    grader = get_llm().with_structured_output(DocRelevance)
    chain = DOC_GRADER_PROMPT | grader

    # Grade docs in parallel — each one is independent. Errors in any
    # single grading call don't kill the node because we catch per-doc.
    async def grade_one(doc):
        try:
            result: DocRelevance = await chain.ainvoke(
                {"question": question, "document": doc.page_content}
            )
            return doc, result.binary_score.lower().strip() == "yes"
        except Exception:  # noqa: BLE001
            # If a single grading call fails, treat that doc as 'not relevant'
            # rather than failing the whole node.
            return doc, False

    grades = await asyncio.gather(*[grade_one(d) for d in documents])
    relevant_docs = [doc for doc, keep in grades if keep]

    fraction_relevant = len(relevant_docs) / len(documents)
    docs_are_relevant = fraction_relevant >= settings.relevance_threshold

    return {
        "documents": relevant_docs if docs_are_relevant else documents,
        "docs_are_relevant": docs_are_relevant,
    }
