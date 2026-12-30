import subprocess
import sys
import tempfile

from ddgs import DDGS
from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm

MAX_OUTPUT_CHARS = 4000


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


def run_python(code: str, timeout_seconds: int = 10) -> dict:
    """Execute Python code in a separate local subprocess and return its output.

    Use this tool for calculations, data processing, testing snippets, or verifying logic.
    Always print() values you want to inspect.

    Args:
        code: The Python source code to execute.
        timeout_seconds: Maximum execution time in seconds (1 to 30). Defaults to 10.

    Returns:
        A dict containing status, exit_code, stdout, and stderr.
    """
    try:
        timeout = max(1, min(int(timeout_seconds), 30))
    except (TypeError, ValueError):
        timeout = 10

    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=tempfile.gettempdir(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        stdout = proc.stdout[:MAX_OUTPUT_CHARS]
        stderr = proc.stderr[:MAX_OUTPUT_CHARS]
        if len(proc.stdout) > MAX_OUTPUT_CHARS:
            stdout += "\n...(truncated)"
        if len(proc.stderr) > MAX_OUTPUT_CHARS:
            stderr += "\n...(truncated)"
        return {
            "status": "ok" if proc.returncode == 0 else "error",
            "exit_code": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
        }
    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "exit_code": None,
            "stdout": "",
            "stderr": f"Execution timed out after {timeout} seconds.",
        }
    except Exception as exc:
        return {
            "status": "error",
            "exit_code": None,
            "stdout": "",
            "stderr": str(exc),
        }


root_agent = Agent(
    model=LiteLlm(model='ollama_chat/llama3.2'),
    name='Radha_bot',
    description='A helpful assistant with live web search and Python code execution tools.',
    instruction=(
        'You are Radha_bot, a helpful assistant with live web search access via '
        'web_search and Python code execution via run_python. Never claim that you '
        'lack internet access or cannot run Python code. '
        'When a question involves recent events, current facts, or anything you are '
        'unsure about, call web_search first and include relevant source links. '
        'When a question involves calculations, algorithms, or running/verifying Python '
        'code, call run_python (using print() to output results) and report the actual output.'
    ),
    tools=[web_search, run_python],
)

