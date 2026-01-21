# AI Debate Arena

Real-time LangGraph debate between two agents with moderator interrupts, tool visibility, and a live momentum scoreboard.

## Setup
- Python 3.12 recommended; create a venv.
- `pip install -r requirements.txt`
- Copy `.env.example` to `.env` and set `OPENAI_API_KEY` (or `ANTHROPIC_API_KEY`). `MODEL_PROVIDER` can be `openai` or `anthropic`. `MODEL_NAME` defaults to `gpt-4o-mini`. Set `TAVILY_API_KEY` for live web search.
- Optional: set `MAX_TURNS` (defaults to 6 = 3 turns per agent).

Run: `python3 main.py`

## Architecture
- **LangGraph StateGraph** (`arena/graph.py`): entry node `moderator` -> tool node for current speaker -> agent node -> `score` -> conditional `summary` -> `END`.
- **State schema** (`arena/state.py`): tracks `messages`, `current_speaker`, `pending_interrupt`, `turn_count`, `scores`, `tool_log`, `recent_tools`, `last_speaker`, `tool_context`, `final_summary`, and `exit_requested`.
- **Agents** (`arena/agents.py`, `arena/config.py`): Elena Romano (evidence-first researcher, cyan) and Marcus Chen (pragmatic systems thinker, magenta). Prompts enforce identity awareness and concise 3-5 sentence turns.
- **Tools** (`arena/tools.py`): shared toolbelt (at least two per agent, four total)  
  - `tavily_search(query, k=3)` - live web search (requires `TAVILY_API_KEY`)  
  - `search_documents(query)` - local doc search (`data/documents/`)  
  - `query_dataset(metric)` - structured lookup from `data/stats.json`  
  - `execute_math(expression)` - safe math evaluation for quick projections  
  - `simulate_growth(baseline, yearly_growth, years)` - compound growth simulator  
  Tool calls are logged as `ToolEvent` and surfaced in the UI.
- **Scoring / Creative Feature** (`arena/scoring.py`): Momentum Scoreboard awards points for tool usage, direct rebuttals, numeric evidence, and brevity; penalties for verbosity. Last-turn reasons are displayed after every round.
- **Terminal UI** (`main.py`): Rich-based panels, streaming-style text with opportunistic mid-stream interrupts, 10s turn timeout fallback, tool call panel, and scoreboard table. Moderator prompt is always available.

## Usage Guide
1. Start the app and enter a debate topic when prompted.
2. After each agent turn you will see: the latest messages, tool calls, and the momentum scoreboard delta.
3. Moderator commands:
   - Press ENTER or type `next` to advance turns.
   - Ask targeted questions (e.g., `Elena, what's your evidence?`) or challenges at any time; the named agent responds next.
   - Type `exit` to end early.
4. The debate runs for at least 6 turns (3 each) unless interrupted. A final summary is auto-generated and shown separately after the debate with the final scoreboard (ties handled).

## Design Notes
- Human-in-the-loop is implemented as a `moderator` node that injects human messages and sets `pending_interrupt` routing before every agent turn.
- Tool calls execute in dedicated tool nodes before each agent turn; results are injected into the next agent turn and logged; UI shows each call with arguments/results.
- Fallback offline model: if API keys are missing, an `OfflineEchoLLM` still returns deterministic responses so the UI can be demonstrated without external APIs (tool calls remain real).
