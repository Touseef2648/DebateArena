from __future__ import annotations

import re
from typing import List, Tuple

from langchain_core.messages import AIMessage, BaseMessage

from .config import AgentProfile
from .state import DebateState, TurnScore
from .tools import ToolEvent


def _count_numbers(text: str) -> int:
    return len(re.findall(r"\\d", text))


def _mentions_opponent(text: str, opponent_name: str) -> bool:
    return opponent_name.lower().split()[0] in text.lower()


def compute_turn_score(
    state: DebateState,
    agent: AgentProfile,
    message: AIMessage,
    tools_used: List[ToolEvent],
) -> TurnScore:
    score = 0.0
    reasons: List[str] = []
    if tools_used:
        bump = min(2.0, 1.0 + 0.5 * len(tools_used))
        score += bump
        reasons.append(f"used {len(tools_used)} tool(s)")
    numbers = _count_numbers(message.content if isinstance(message.content, str) else "")
    if numbers:
        score += 0.5
        reasons.append("included concrete numbers")
    opponent_key = "marcus" if agent.key == "elena" else "elena"
    opponent_name = opponent_key.capitalize()
    if _mentions_opponent(message.content, opponent_name):
        score += 0.5
        reasons.append("directly addressed opponent")
    length = len(message.content.split()) if isinstance(message.content, str) else 0
    if length > 140:
        score -= 0.5
        reasons.append("too verbose")
    if "evidence" in message.content.lower():
        score += 0.25
        reasons.append("flagged evidence")
    if not reasons:
        reasons.append("baseline")
    return TurnScore(agent=agent.key, awarded=round(score, 2), reasons=", ".join(reasons))


def apply_turn_score(state: DebateState, turn_score: TurnScore) -> DebateState:
    updated = dict(state["scores"])
    updated[turn_score.agent] = updated.get(turn_score.agent, 0.0) + turn_score.awarded
    return {**state, "scores": updated, "last_score": turn_score}
