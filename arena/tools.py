from __future__ import annotations

import ast
import json
import math
import statistics
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from langchain_core.tools import tool

# Prefer modern langchain_tavily; fall back to legacy community tool if missing.
try:
    from langchain_tavily import TavilySearch
except ImportError:  # pragma: no cover
    try:
        from langchain_community.tools.tavily_search import TavilySearchResults as TavilySearch  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "TavilySearch unavailable. Install langchain-tavily or langchain-community."
        ) from exc

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "data" / "documents"
STATS_PATH = BASE_DIR / "data" / "stats.json"


@dataclass
class ToolEvent:
    agent: str
    tool: str
    args: Dict[str, str]
    result: str


def _simple_score(text: str, query: str) -> float:
    haystack = text.lower()
    needles = [word for word in query.lower().split() if len(word) > 3]
    if not needles:
        return 0.0
    matches = sum(1 for word in needles if word in haystack)
    return matches / len(needles)


@tool
def search_documents(query: str) -> Dict[str, object]:
    """Search the local briefing documents for supporting evidence."""
    docs: List[Dict[str, str]] = []
    for path in DOCS_DIR.glob("*.txt"):
        text = path.read_text()
        score = _simple_score(text, query)
        docs.append({"title": path.stem, "score": score, "content": text.strip()})
    docs.sort(key=lambda item: item["score"], reverse=True)
    top = docs[:3]
    return {"query": query, "results": top}


def _safe_eval(expr: str) -> float:
    allowed_names = {name: getattr(math, name) for name in dir(math) if not name.startswith("_")}
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Call, ast.Attribute, ast.Subscript, ast.Lambda, ast.FunctionDef)):
            msg = f"expression '{expr}' contains disallowed operations"
            raise ValueError(msg)
    code = compile(tree, filename="<expr>", mode="eval")
    return float(eval(code, {"__builtins__": {}}, allowed_names))


@tool
def execute_math(expression: str) -> Dict[str, object]:
    """Evaluate a math expression with safe operations (use for projections)."""
    value = _safe_eval(expression)
    return {"expression": expression, "result": value}


def _load_stats() -> List[Dict[str, object]]:
    with STATS_PATH.open() as f:
        return json.load(f)


@tool
def query_dataset(metric: str) -> Dict[str, object]:
    """Look up a metric in the local structured dataset."""
    stats = _load_stats()
    metric_lower = metric.lower()
    matches = [row for row in stats if metric_lower in row["metric"]]
    if not matches:
        matches = [row for row in stats if metric_lower in row["note"].lower()]
    return {"metric": metric, "matches": matches}


@tool
def simulate_growth(baseline: float, yearly_growth: float, years: int) -> Dict[str, object]:
    """Project growth over time using compound interest style math."""
    values = [baseline * ((1 + yearly_growth) ** yr) for yr in range(years + 1)]
    deltas = [values[idx + 1] - values[idx] for idx in range(len(values) - 1)]
    avg_delta = statistics.mean(deltas) if deltas else 0.0
    return {"baseline": baseline, "yearly_growth": yearly_growth, "years": years, "series": values, "avg_delta": avg_delta}


@tool
def tavily_search(query: str, k: int = 3) -> Dict[str, object]:
    """Live web search via Tavily for fresh evidence."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return {"query": query, "error": "missing TAVILY_API_KEY"}
    try:
        search = TavilySearch(k=k)
        raw = search.invoke(query)
        results = raw if isinstance(raw, list) else raw.get("results", raw)
        formatted = []
        for item in results[:k]:
            title = item.get("title") or item.get("url") or "result"
            url = item.get("url", "")
            snippet = (item.get("content") or item.get("snippet") or "")[:160]
            formatted.append({"title": title, "url": url, "snippet": snippet})
        return {"query": query, "results": formatted}
    except Exception as exc:
        return {"query": query, "error": str(exc)}


def default_tools():
    return [tavily_search, search_documents, query_dataset, execute_math, simulate_growth]
