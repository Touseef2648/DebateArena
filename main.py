from __future__ import annotations

import os
import time
import sys
import select
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from typing import List, Optional

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from arena.graph import build_app
from arena.state import DebateState
from arena.tools import ToolEvent


console = Console()


def render_header(topic: str, turn: int, max_turns: int):
    banner = f"AI DEBATE ARENA - Topic: {topic} - Turn {turn}/{max_turns}"
    console.print(Panel(banner, style="bold white on blue"))


def render_scores(state: DebateState, profiles):
    table = Table(title="Momentum Scoreboard", expand=True)
    table.add_column("Agent")
    table.add_column("Score", justify="right")
    table.add_column("Last Turn")
    for key, profile in profiles.items():
        score_val = f"{state['scores'].get(key, 0.0):.2f}"
        last = ""
        if state.get("last_score") and state["last_score"].agent == key:
            last = f"+{state['last_score'].awarded:.2f} ({state['last_score'].reasons})"
        table.add_row(profile.name, score_val, last)
    console.print(table)


def render_tools(events: List[ToolEvent]):
    if not events:
        return
    lines = []
    for ev in events:
        lines.append(f"[tool] {ev.agent} used {ev.tool} with {ev.args} -> {ev.result}")
    console.print(Panel("\n".join(lines), title="Tool usage", border_style="yellow"))


def stream_text(content: str, style: str) -> Optional[str]:
    """Lightweight streaming effect with opportunistic interrupt capture."""
    for chunk in content.split(" "):
        console.print(chunk, end=" ", style=style, soft_wrap=True)
        console.file.flush()
        time.sleep(0.01)
        if select.select([sys.stdin], [], [], 0)[0]:
            interrupt = sys.stdin.readline().strip()
            console.print("\n[moderator interrupt captured]", style="yellow")
            return interrupt
    console.print()
    return None


def invoke_with_timeout(app, state: DebateState, timeout: float = 10.0):
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(app.invoke, state)
        try:
            return future.result(timeout=timeout), False
        except TimeoutError:
            future.cancel()
            next_speaker = "marcus" if state["current_speaker"] == "elena" else "elena"
            fallback = dict(state)
            fallback.update(
                {
                    "messages": [],
                    "current_speaker": next_speaker,
                    "last_speaker": state["current_speaker"],
                    "pending_interrupt": None,
                    "turn_count": state["turn_count"] + 1,
                }
            )
            console.print("[red]Agent turn exceeded time limit; skipping to next.[/red]")
            return fallback, True


def main():
    load_dotenv()
    app, profiles = build_app()
    topic = Prompt.ask("Enter debate topic", default="Should AI development be regulated by governments?")
    turns = int(os.getenv("MAX_TURNS", "6"))
    state: DebateState = {
        "messages": [],
        "tool_log": [],
        "topic": topic,
        "current_speaker": "elena",
        "last_speaker": None,
        "pending_interrupt": None,
        "moderator_prompt": None,
        "turn_count": 0,
        "max_turns": turns,
        "scores": {"elena": 0.0, "marcus": 0.0},
        "last_score": None,
        "exit_requested": False,
        "last_tool_event": None,
        "recent_tools": [],
        "tool_context": "",
        "final_summary": None,
    }
    shown = 0
    console.print(
        Panel(
            "Type a question or challenge at any time. Press ENTER for next turn. "
            "Commands: 'exit' to end, agent names to direct questions.",
            border_style="green",
        )
    )
    while True:
        render_header(state["topic"], state["turn_count"], state["max_turns"])
        with console.status(f"{state['current_speaker'].title()} is responding..."):
            state, timed_out = invoke_with_timeout(app, state)
        new_messages = state["messages"][shown:]
        shown = len(state["messages"])
        for msg in new_messages:
            if msg.type == "human":
                console.print(Panel(msg.content, title="Moderator", border_style="white"))
            else:
                speaker = state.get("last_speaker", "agent")
                style = "cyan" if speaker == "elena" else "magenta"
                interrupt = stream_text(msg.content, style=style)
                if interrupt:
                    state["moderator_prompt"] = interrupt
                    state["pending_interrupt"] = "elena" if "elena" in interrupt.lower() else (
                        "marcus" if "marcus" in interrupt.lower() else state["current_speaker"]
                    )
                    break
        render_tools(state.get("recent_tools") or [])
        render_scores(state, profiles)
        if state.get("exit_requested") or state["turn_count"] >= state["max_turns"]:
            console.print(Panel("Debate concluded.", border_style="red"))
            break
        user_input = Prompt.ask("Moderator", default="next")
        cleaned = (user_input or "").strip()
        if cleaned.lower() in {"exit", "quit"}:
            state["exit_requested"] = True
        elif cleaned and cleaned.lower() not in {"next"}:
            state["moderator_prompt"] = cleaned
        else:
            state["moderator_prompt"] = None
        state["recent_tools"] = []
    if state.get("final_summary"):
        console.print(Panel(state["final_summary"], title="Debate Summary", border_style="cyan"))

if __name__ == "__main__":
    main()
