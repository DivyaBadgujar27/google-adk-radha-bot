from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools.agent_tool import AgentTool

from .sub_agents import code_agent, search_agent, time_agent

root_agent = Agent(
    model=LiteLlm(model="ollama_chat/llama3.2"),
    name="Radha_bot",
    description="Coordinator assistant that delegates web search, Python execution, and time queries to specialized sub-agents.",
    instruction=(
        "You are Radha_bot, a helpful assistant with three tools:\n"
        "1. search_agent: searches the live web for news, facts, and online information.\n"
        "2. code_agent: runs Python code for calculations, scripts, and data processing.\n"
        "3. time_agent: gets the current date, time, and day of week in any timezone.\n"
        "If the user asks what tools you have or what you can do, list these three tools "
        "in plain text and do not call any tool.\n"
        "Only call a tool when the user asks you to search the web, run Python code, or "
        "check the time. Never claim you lack internet access, cannot run Python, or cannot "
        "check the time. Call one tool at a time and summarize the result clearly."
    ),
    tools=[
        AgentTool(agent=search_agent),
        AgentTool(agent=code_agent),
        AgentTool(agent=time_agent),
    ],
)
