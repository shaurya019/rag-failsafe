"""Retrieve node — pulls top-k docs from the vector store."""
from __future__ import annotations

from app.core.errors import ErrorCode, ErrorInfo
from app.core.guards import node_guard
from app.core.llm import get_retriever
from app.core.state import GraphState

NODE_NAME = "retrieve"


@node_guard(NODE_NAME, error_code_on_failure=ErrorCode.RETRIEVER_FAILURE)
async def retrieve(state: GraphState) -> dict:
    question = (state.get("rewritten_question") or state.get("question") or "").strip()

    if not question:
        # Don't raise — write a typed error. This is a validation failure,
        # not an infrastructure failure, so it doesn't consume a retry.
        return {
            "error": ErrorInfo(
                code=ErrorCode.EMPTY_QUERY,
                node=NODE_NAME,
                user_message="Please enter a question.",
            ),
        }

    retriever = get_retriever()
    docs = await retriever.ainvoke(question)

    if not docs:
        return {
            "documents": [],
            "error": ErrorInfo(
                code=ErrorCode.NO_DOCUMENTS_FOUND,
                node=NODE_NAME,
                user_message="We couldn't find any information relevant to your question.",
            ),
        }

    return {"documents": docs, "used_web_search": False}
