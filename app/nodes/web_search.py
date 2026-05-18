"""web_search node — Corrective-RAG fallback when the local corpus is weak."""
from __future__ import annotations

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.documents import Document

from app.core.config import settings
from app.core.errors import ErrorCode
from app.core.guards import node_guard
from app.core.state import GraphState

NODE_NAME = "web_search"


@node_guard(
    NODE_NAME,
    timeout_s=settings.web_search_timeout_s,
    error_code_on_failure=ErrorCode.WEB_SEARCH_FAILURE,
)
async def web_search(state: GraphState) -> dict:
    question = state.get("rewritten_question") or state["question"]

    tool = TavilySearchResults(max_results=settings.top_k, api_key=settings.tavily_api_key)
    results = await tool.ainvoke({"query": question})

    # Tavily returns a list of dicts with 'content' and 'url'
    web_docs = [
        Document(
            page_content=r.get("content", ""),
            metadata={"source": r.get("url", "web"), "from_web": True},
        )
        for r in results
        if r.get("content")
    ]

    # Append to whatever we already had (some local relevant docs might still help)
    combined = (state.get("documents") or []) + web_docs

    return {"documents": combined, "used_web_search": True}
