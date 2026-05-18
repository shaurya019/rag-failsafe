"""Typed errors written to state.

Rules:
- Nodes NEVER raise. On failure they write an ErrorInfo to state["error"].
- Downstream routers/nodes inspect state["error"].code to decide what to do.
- The API layer maps ErrorCode -> user-facing message (no stack traces leak).
"""
from __future__ import annotations

import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


class ErrorCode(str, Enum):
    # Infrastructure
    TIMEOUT = "TIMEOUT"
    LLM_FAILURE = "LLM_FAILURE"
    RETRIEVER_FAILURE = "RETRIEVER_FAILURE"
    WEB_SEARCH_FAILURE = "WEB_SEARCH_FAILURE"

    # Validation / data
    EMPTY_QUERY = "EMPTY_QUERY"
    NO_DOCUMENTS_FOUND = "NO_DOCUMENTS_FOUND"
    PARSE_ERROR = "PARSE_ERROR"

    # Graph-level
    RETRY_BUDGET_EXHAUSTED = "RETRY_BUDGET_EXHAUSTED"
    RECURSION_LIMIT = "RECURSION_LIMIT"

    # Catch-all
    UNKNOWN = "UNKNOWN"


# Map ErrorCode -> safe message we'd be happy to show a user.
# Never includes internals. The API layer reads this.
USER_FACING_MESSAGES: dict[ErrorCode, str] = {
    ErrorCode.TIMEOUT: "The request took too long. Please try again.",
    ErrorCode.LLM_FAILURE: "Our AI service is temporarily unavailable. Please try again shortly.",
    ErrorCode.RETRIEVER_FAILURE: "We couldn't search our knowledge base right now. Please try again.",
    ErrorCode.WEB_SEARCH_FAILURE: "Web search is temporarily unavailable.",
    ErrorCode.EMPTY_QUERY: "Please enter a question.",
    ErrorCode.NO_DOCUMENTS_FOUND: "We couldn't find any information relevant to your question.",
    ErrorCode.PARSE_ERROR: "We received an unexpected response. Please try rephrasing your question.",
    ErrorCode.RETRY_BUDGET_EXHAUSTED: "We tried a few times but couldn't get a good answer. Please rephrase or try again later.",
    ErrorCode.RECURSION_LIMIT: "The request became too complex. Please try a simpler question.",
    ErrorCode.UNKNOWN: "Something went wrong. Please try again.",
}


@dataclass
class ErrorInfo:
    """Structured error stored in graph state.

    `details` is for logs only — never returned to clients.
    `user_message` is safe for the frontend.
    """
    code: ErrorCode
    node: str
    user_message: str
    details: Optional[str] = None  # stack trace / debug info, INTERNAL ONLY
    attempt: int = 1
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @classmethod
    def from_exception(
        cls,
        exc: BaseException,
        *,
        node: str,
        code: ErrorCode = ErrorCode.UNKNOWN,
        attempt: int = 1,
    ) -> "ErrorInfo":
        return cls(
            code=code,
            node=node,
            user_message=USER_FACING_MESSAGES[code],
            details="".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
            attempt=attempt,
        )

    def to_public_dict(self) -> dict:
        """Safe-to-serialize-to-frontend representation. No `details`."""
        return {
            "code": self.code.value,
            "user_message": self.user_message,
            "trace_id": self.trace_id,
        }
