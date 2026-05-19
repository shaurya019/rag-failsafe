"""Frontend-safe response envelope.

Every /ask response — success OR failure — has the same shape so the frontend
only has to handle one schema. Errors NEVER include stack traces.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class ErrorPayload(BaseModel):
    code: str
    user_message: str
    trace_id: str


class AskResponse(BaseModel):
    """Single envelope the frontend handles.

    status='ok'      -> answer is populated
    status='partial' -> we got SOMETHING but also hit an error (e.g. retry budget
                        exhausted on grading but generation succeeded). Both
                        answer and error are populated; frontend decides.
    status='error'   -> answer is empty, only error is populated.
    """
    status: Literal["ok", "partial", "error"]
    answer: Optional[str] = None
    used_web_search: bool = False
    error: Optional[ErrorPayload] = None
    trace_id: str
