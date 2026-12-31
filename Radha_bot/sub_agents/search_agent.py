from ddgs import DDGS
from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm


def web_search(query: str, max_results: int = 5) -> dict:
    """Search the web using DuckDuckGo and return matching results.

    Use this tool for recent events, live facts, or information you are unsure about.

    Args:
        query: The search query string.
        max_results: Maximum number of results to return (1 to 8). Defaults to 5.

    Returns:
        A dict containing the search status, query, and a list of results with
        title, url, and snippet fields.
    """
    try:
        limit = max(1, min(int(max_results), 8))
    except (TypeError, ValueError):
        limit = 5
    try:
        with DDGS() as ddgs:
            raw_results = list(ddgs.text(query, max_results=limit))
        results = [
            {
                "title": item.get("title", ""),
                "url": item.get("href", ""),
                "snippet": item.get("body", ""),
            }
            for item in raw_results
        ]
        return {"status": "ok", "query": query, "results": results}
    except Exception as exc:
        return {"status": "error", "query": query, "error": str(exc), "results": []}


search_agent = Agent(
    model=LiteLlm(model="ollama_chat/llama3.2"),
    name="search_agent",
    description="Searches the live web for recent events, news, current facts, and online information.",
    instruction=(
        "You are search_agent. You have live web search access via the web_search tool. "
        "Never claim you lack internet access. Call web_search to look up facts or recent "
        "information, summarize clearly, and include relevant source URLs."
    ),
    tools=[web_search],
)

