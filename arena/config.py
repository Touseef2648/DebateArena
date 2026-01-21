from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI
from langchain_core.tools import BaseTool

from .tools import default_tools


@dataclass
class AgentProfile:
    key: str
    name: str
    persona: str
    style: str
    color: str
    tools: List[BaseTool]


def build_profiles() -> Dict[str, AgentProfile]:
    tools = default_tools()
    return {
        "elena": AgentProfile(
            key="elena",
            name="Elena Romano",
            persona="Academic researcher focused on evidence and precedent.",
            style="Synthesizes studies, cites findings, and is precise with definitions.",
            color="cyan",
            tools=tools,
        ),
        "marcus": AgentProfile(
            key="marcus",
            name="Marcus Chen",
            persona="Pragmatic systems thinker centered on implementation trade-offs.",
            style="Grounded in operational details, stress-tests proposals, highlights risk.",
            color="magenta",
            tools=tools,
        ),
    }


class OfflineEchoLLM(BaseChatModel):
    """Deterministic model used when API keys are missing."""

    model_name: str = "offline-echo"
    persona: Optional[str] = None

    @property
    def _llm_type(self) -> str:
        return "offline-echo"

    def _generate(self, messages, stop=None, run_manager=None) -> ChatResult:
        last_non_system = next((m for m in reversed(messages) if getattr(m, "type", "") != "system"), None)
        last_content = getattr(last_non_system, "content", "")
        content = f"(offline mode) {self.persona or 'debater'} responding to: {last_content}"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])


def load_llm() -> BaseChatModel:
    """Load the configured chat model. Defaults to OpenAI."""
    provider = os.getenv("MODEL_PROVIDER", "openai").lower()
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
    temperature = float(os.getenv("MODEL_TEMPERATURE", "0.4"))
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if provider == "anthropic" and anthropic_key:
        return ChatAnthropic(model=model_name, temperature=temperature, streaming=True)
    if provider == "openai" and openai_key:
        return ChatOpenAI(model=model_name, temperature=temperature, streaming=True)
    return OfflineEchoLLM(persona="fallback debater")
