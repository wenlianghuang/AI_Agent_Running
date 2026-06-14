"""Built-in agent tools (non-MCP)."""
from __future__ import annotations

from langchain_core.tools import tool
from tavily import TavilyClient

from agent_platform.config import TAVILY_API_KEY, TAVILY_MAX_RESULTS


def _format_tavily_results(response: dict) -> str:
    lines: list[str] = []
    answer = response.get("answer")
    if answer:
        lines.append(f"Summary: {answer}")

    results = response.get("results") or []
    if not results:
        if lines:
            return "\n\n".join(lines)
        return "No search results found."

    lines.append("Results:")
    for i, item in enumerate(results, 1):
        title = item.get("title", "(no title)")
        url = item.get("url", "")
        content = (item.get("content") or "")[:400]
        lines.append(f"{i}. {title}\n   {url}\n   {content}")
    return "\n".join(lines)


@tool
def search_web(query: str) -> str:
    """Search the web for current news, facts, or general knowledge."""
    if not TAVILY_API_KEY:
        return "Error: TAVILY_API_KEY is not configured in .env"
    try:
        client = TavilyClient(api_key=TAVILY_API_KEY)
        response = client.search(query=query, max_results=TAVILY_MAX_RESULTS)
        return _format_tavily_results(response)
    except Exception as exc:
        return f"Search error: {exc}"


def get_builtin_tools() -> list:
    """Return enabled built-in LangChain tools."""
    from agent_platform.tools.file_edit import get_file_edit_tools

    tools = list(get_file_edit_tools())
    if TAVILY_API_KEY:
        tools.append(search_web)
    return tools
