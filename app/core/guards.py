"""@node_guard — wraps every node body with our safety contract.

What a guarded node guarantees:
  1. Never raises. Failures become an ErrorInfo on state["error"].
  2. Has a hard timeout. asyncio.wait_for kills runaway calls.
  3. Increments state["node_attempts"][node_name] on every entry.
  4. If state["node_attempts"][node_name] > max_node_retries, the node
     short-circuits and writes RETRY_BUDGET_EXHAUSTED to state.

This is the single place where exception-handling policy lives so node
bodies stay focused on RAG logic.
"""
from __future__ import annotations

import asyncio
import functools
import logging
from typing import Awaitable, Callable, Optional

from app.core.config import settings
from app.core.errors import ErrorCode, ErrorInfo
from app.core.state import GraphState

logger = logging.getLogger(__name__)

NodeFn = Callable[[GraphState], Awaitable[dict]]


def node_guard(
    name: str,
    *,
    timeout_s: Optional[float] = None,
    error_code_on_failure: ErrorCode = ErrorCode.UNKNOWN,
    max_retries: Optional[int] = None,
) -> Callable[[NodeFn], NodeFn]:
    """Decorator factory.

    Args:
        name: Node name. Used in logs and ErrorInfo.node.
        timeout_s: Wall-clock budget for this node. Defaults to settings.node_timeout_s.
        error_code_on_failure: ErrorCode written when the node body raises.
        max_retries: How many times this node may be re-entered before we
            give up. Defaults to settings.max_node_retries.
    """
    effective_timeout = timeout_s if timeout_s is not None else settings.node_timeout_s
    effective_max = max_retries if max_retries is not None else settings.max_node_retries

    def decorator(fn: NodeFn) -> NodeFn:
        @functools.wraps(fn)
        async def wrapper(state: GraphState) -> dict:
            # --- 1. Bump per-node attempt counter ---
            attempts = dict(state.get("node_attempts") or {})
            attempts[name] = attempts.get(name, 0) + 1
            current_attempt = attempts[name]

            logger.info(
                "node=%s attempt=%d/%d trace_id=%s",
                name, current_attempt, effective_max,
                state.get("trace_id", "-"),
            )

            # --- 2. Hard cap on per-node retries ---
            if current_attempt > effective_max:
                logger.warning(
                    "node=%s exhausted retries (%d). Routing to fallback.",
                    name, effective_max,
                )
                return {
                    "node_attempts": attempts,
                    "error": ErrorInfo(
                        code=ErrorCode.RETRY_BUDGET_EXHAUSTED,
                        node=name,
                        user_message="We tried a few times but couldn't get a good answer. Please rephrase or try again later.",
                        attempt=current_attempt,
                        details=f"Node {name} exceeded max_retries={effective_max}",
                    ),
                }

            # --- 3. Run the node body with a timeout and a catch-all ---
            try:
                result = await asyncio.wait_for(fn(state), timeout=effective_timeout)
            except asyncio.TimeoutError:
                logger.warning("node=%s TIMED OUT after %.1fs", name, effective_timeout)
                return {
                    "node_attempts": attempts,
                    "error": ErrorInfo(
                        code=ErrorCode.TIMEOUT,
                        node=name,
                        user_message="The request took too long. Please try again.",
                        attempt=current_attempt,
                        details=f"Exceeded {effective_timeout}s in {name}",
                    ),
                }
            except Exception as exc:  # noqa: BLE001 — intentional catch-all
                logger.exception("node=%s raised %s", name, type(exc).__name__)
                return {
                    "node_attempts": attempts,
                    "error": ErrorInfo.from_exception(
                        exc,
                        node=name,
                        code=error_code_on_failure,
                        attempt=current_attempt,
                    ),
                }

            # --- 4. Success: clear any prior error from THIS node ---
            # (a failed retrieve followed by a successful retrieve shouldn't
            # leave a stale error on state)
            if not isinstance(result, dict):
                logger.error("node=%s returned non-dict %r", name, type(result))
                return {
                    "node_attempts": attempts,
                    "error": ErrorInfo(
                        code=ErrorCode.PARSE_ERROR,
                        node=name,
                        user_message="We received an unexpected response. Please try rephrasing your question.",
                        attempt=current_attempt,
                        details=f"Node returned {type(result).__name__}, expected dict",
                    ),
                }

            result.setdefault("node_attempts", attempts)
            # Clear error if this node succeeded and it was the one that failed
            existing_error = state.get("error")
            if existing_error and existing_error.node == name:
                result.setdefault("error", None)
            return result

        return wrapper

    return decorator
