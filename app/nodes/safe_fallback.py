"""safe_fallback — terminal node when retries are exhausted.

This node NEVER fails. It produces a frontend-safe response so the API
always has a clean envelope to return, even when everything else broke.
"""
from __future__ import annotations

from app.core.errors import USER_FACING_MESSAGES, ErrorCode, ErrorInfo
from app.core.state import GraphState

NODE_NAME = "safe_fallback"


# Deliberately NOT wrapped in @node_guard. We need a hard guarantee
# that this node never errors — wrapping it would just add a layer
# whose own failure mode we'd have to handle.
async def safe_fallback(state: GraphState) -> dict:
    err = state.get("error")
    if err is None:
        # Reached fallback without a specific error — synthesize one.
        err = ErrorInfo(
            code=ErrorCode.UNKNOWN,
            node="graph",
            user_message=USER_FACING_MESSAGES[ErrorCode.UNKNOWN],
        )

    # We may still have a partial generation. Return whatever's useful,
    # along with the error so the API can decide how to render.
    return {
        "generation": state.get("generation") or "",
        "error": err,
    }
