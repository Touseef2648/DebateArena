from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Dict, Literal, Optional

from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict

from .tools import ToolEvent


@dataclass
class TurnScore:
    agent: str
    awarded: float
    reasons: str


class DebateState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    tool_log: Annotated[list[ToolEvent], operator.add]
    topic: str
    current_speaker: Literal["elena", "marcus"]
    last_speaker: Optional[Literal["elena", "marcus"]]
    pending_interrupt: Optional[Literal["elena", "marcus"]]
    moderator_prompt: Optional[str]
    turn_count: int
    max_turns: int
    scores: Dict[str, float]
    last_score: Optional[TurnScore]
    exit_requested: bool
    last_tool_event: Optional[ToolEvent]
    recent_tools: Optional[list[ToolEvent]]
    tool_context: Optional[str]
    final_summary: Optional[str]
