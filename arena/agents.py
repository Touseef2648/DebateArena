from __future__ import annotations

import json
from typing import Callable, Dict, List, Tuple

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import BaseTool

from .config import AgentProfile, build_profiles, load_llm
from .state import DebateState
from .tools import ToolEvent, default_tools


def build_agent_prompt(profile: AgentProfile) -> ChatPromptTemplate:
    system = (
        f"You are {profile.name}, {profile.persona} "
        f"with style: {profile.style}. Keep responses concise (3-5 sentences) "
        "and acknowledge the moderator when addressed by name."
    )
    return ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("system", "Debate topic: {topic}"),
            ("system", "Scoreboard: {scores}"),
            MessagesPlaceholder("messages"),
            ("system", "Use provided tool findings when available. Address the last speaker directly."),
        ]
    )


def _plan_tools(state: DebateState, tools: List[BaseTool]) -> List[Tuple[BaseTool, Dict[str, object]]]:
    """Lightweight heuristics to pick tools each turn."""
    if not tools:
        return []
    last_msg = state["messages"][-1].content if state["messages"] else ""
    last_snippet = str(last_msg)[:200]
    planned: List[Tuple[BaseTool, Dict[str, object]]] = []
    search_tool = next((t for t in tools if t.name == "tavily_search"), None) or next(
        (t for t in tools if t.name == "search_documents"), None
    )
    dataset_tool = next((t for t in tools if t.name == "query_dataset"), None)
    math_tool = next((t for t in tools if t.name == "execute_math"), None)
    growth_tool = next((t for t in tools if t.name == "simulate_growth"), None)
    if search_tool:
        base_query = state["topic"]
        if last_snippet and last_snippet.strip() and last_snippet.strip().lower() not in base_query.lower():
            query = f"{base_query} {last_snippet}"
        else:
            query = base_query
        planned.append((search_tool, {"query": query}))
    if dataset_tool:
        topic_lower = state["topic"].lower()
        if "regul" in topic_lower:
            key = "ai_regulation_support"
        elif "open" in topic_lower or "source" in topic_lower:
            key = "open_source_share"
        elif "carbon" in topic_lower or "climate" in topic_lower:
            key = "carbon_tax_effect"
        else:
            key = "audit_savings"
        planned.append((dataset_tool, {"metric": key}))
    if math_tool:
        planned.append((math_tool, {"expression": "1.07 ** 5"}))
    if growth_tool:
        planned.append((growth_tool, {"baseline": 1.0, "yearly_growth": 0.12, "years": 3}))
    return planned[:2]


def _execute_tools(agent: AgentProfile, planned: List[Tuple[BaseTool, Dict[str, object]]]) -> Tuple[List[ToolEvent], str]:
    events: List[ToolEvent] = []
    summaries: List[str] = []
    for tool, args in planned:
        try:
            result = tool.invoke(args)
            if isinstance(result, str):
                result_summary = result[:280]
            else:
                result_summary = json.dumps(result, default=str)[:280]
        except Exception as exc:  # graceful tool failure
            result_summary = f"error: {exc}"
        events.append(ToolEvent(agent=agent.key, tool=tool.name, args=args, result=result_summary))
        summaries.append(f"{tool.name}: {result_summary}")
    ctx = "\n".join(summaries)
    return events, ctx


def agent_node(profile: AgentProfile, model_factory: Callable[[], object] = load_llm):
    prompt = build_agent_prompt(profile)
    tools = profile.tools or default_tools()
    llm = model_factory()
    chain = prompt | llm

    def node(state: DebateState) -> Dict[str, object]:
        history = list(state["messages"])
        tool_context = state.get("tool_context") or ""
        if tool_context:
            history.append(SystemMessage(content=f"Tool results to cite:\n{tool_context}"))
        # Avoid assuming prior speaker on the first turn.
        if state["turn_count"] == 0:
            history = [m for m in history if not isinstance(m, AIMessage)]
            history.append(
                SystemMessage(
                    content="This is the first agent turn. Do not thank or reference prior speakers; start directly with your position."
                )
            )
        response: AIMessage = chain.invoke({"messages": history, "topic": state["topic"], "scores": state["scores"]})
        # Always advance the turn and hand off to the other agent, even when handling an interrupt.
        next_speaker = "marcus" if profile.key == "elena" else "elena"
        increment = 1
        updated_state = {
            "messages": [response],
            "current_speaker": next_speaker,
            "last_speaker": profile.key,
            "pending_interrupt": None,
            "turn_count": state["turn_count"] + increment,
            "tool_context": "",
        }
        return updated_state

    return node


def tool_node(profile: AgentProfile):
    tools = profile.tools or default_tools()

    def node(state: DebateState) -> Dict[str, object]:
        planned = _plan_tools(state, tools)
        events, context = _execute_tools(profile, planned)
        combined_log = (state.get("tool_log") or []) + events
        return {
            "tool_log": events,
            "recent_tools": events,
            "tool_context": context,
            "last_tool_event": events[-1] if events else state.get("last_tool_event"),
        }

    return node


def get_agents_with_tools():
    profiles = build_profiles()
    agent_nodes = {key: agent_node(profile) for key, profile in profiles.items()}
    tool_nodes = {key: tool_node(profile) for key, profile in profiles.items()}
    return profiles, agent_nodes, tool_nodes
