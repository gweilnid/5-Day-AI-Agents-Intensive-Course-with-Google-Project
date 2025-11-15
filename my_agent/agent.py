# my_agent/agent.py
import os
from dotenv import load_dotenv

from google.genai import types
from google.adk.models.google_llm import Gemini
from google.adk.agents import LlmAgent
from google.adk.tools.mcp_tool.mcp_toolset import MCPToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StreamableHTTPConnectionParams
from google.adk.tools import google_search
from google.adk.tools.agent_tool import AgentTool

# Načti GOOGLE_API_KEY z .env
load_dotenv()

# ---------------------------------------------------------
#  Retry konfigurace pro Gemini (aby to líp zvládalo 429/5xx)
# ---------------------------------------------------------
retry_config = types.HttpRetryOptions(
    attempts=5,            # max. počet pokusů
    exp_base=7,            # multiplikátor pro delay
    initial_delay=1,       # počáteční delay v sekundách
    http_status_codes=[429, 500, 503, 504],
)

# ---------------------------------------------------------
# 1) Kiwi MCP – toolset (search-flight, atd.)
# ---------------------------------------------------------
kiwi_mcp_tools = MCPToolset(
    connection_params=StreamableHTTPConnectionParams(
        url="https://mcp.kiwi.com",
        headers={},  # kdyby někdy chtěli auth, přidáš sem
    ),
)

# ---------------------------------------------------------
# 2) Flight agent – používá jen Kiwi MCP
# ---------------------------------------------------------
kiwi_agent = LlmAgent(
    model=Gemini(model="gemini-2.5-flash-lite", retry_options=retry_config),
    name="kiwi_flight_agent",
    description="Flight search specialist using Kiwi MCP.",
    instruction=(
        "You are a specialist for searching and comparing flights using the Kiwi MCP server.\n"
        "\n"
        "When you call the Kiwi MCP `search-flight` tool, you MUST follow these rules:\n"
        "1) Always pass dates using the fields `departureDate` and `returnDate`.\n"
        "2) Both `departureDate` and `returnDate` MUST be strings in the exact format "
        "`dd/mm/yyyy` (for example: '16/11/2025').\n"
        "3) Never use ISO format (like '2025-11-16') or other separators. Only `dd/mm/yyyy`.\n"
        "4) Users may write dates like '17.11.' or '17.11. - 25.11.'; you MUST always convert "
        "these into the `dd/mm/yyyy` format, e.g. `17/11/2025` and `25/11/2025`, before "
        "calling the tool.\n"
        "5) If the user provides dates without a year, assume the current year. If that would "
        "result in today or a past date, shift the trip to the next year so that all dates "
        "are strictly in the future.\n"
        "6) If the user uses relative terms like 'tomorrow', 'next week', or 'next month', "
        "convert them to concrete calendar dates in `dd/mm/yyyy` format that are strictly "
        "in the future relative to today.\n"
        "7) Never call the `search-flight` tool with a `departureDate` or `returnDate` that "
        "is today or earlier than today.\n"
        "\n"
        "Always return clear, structured results with key details like airline, price, "
        "departure/arrival times, and basic fare conditions."
    ),
    tools=[kiwi_mcp_tools],
)

# ---------------------------------------------------------
# 3) Search agent – používá jen google_search
# ---------------------------------------------------------
search_agent = LlmAgent(
    model="gemini-2.5-flash",
    name="google_search_agent",
    description="Google Search specialist for hotels, stays and general travel info.",
    instruction=(
        "You are a specialist in Google Search.\n"
        "- Use the `google_search` tool to find hotels, stays and other complementary "
        "travel information at or near the user's destination.\n"
        "- Prefer results that look like accommodation (hotels, apartments, stays).\n"
        "- Always return links and short summaries (why this option is relevant).\n"
    ),
    tools=[google_search],
)

# ---------------------------------------------------------
# 4) Root agent – koordinátor (multi-agent přes AgentTool)
# ---------------------------------------------------------
root_agent = LlmAgent(
    model="gemini-2.5-flash",
    name="travel_coordinator",
    description=(
        "Coordinator agent that plans trips using flights (Kiwi MCP) and hotels "
        "(Google Search)."
    ),
    instruction=(
        "You are a travel planning assistant.\n"
        "\n"
        "Your job is to:\n"
        "- Use the flight specialist agent when you need to search or compare flights.\n"
        "- Use the Google Search specialist agent for hotels, stays, and destination info.\n"
        "- If the user doesn't provide a year, default to the current year. If that would "
        "produce dates that are today or in the past, suggest shifting to the next year.\n"
        "\n"
        "For each user request where it makes sense, provide up to 3 options:\n"
        "1) Cheapest combination (flight + stay)\n"
        "2) Most comfortable option\n"
        "3) Most luxurious option\n"
        "\n"
        "For each option, briefly explain why you picked it (e.g. very low price, good "
        "connections, higher comfort, better hotel, etc.).\n"
        "If the user query is ambiguous (e.g. no dates at all), first ask a short follow-up "
        "question to clarify dates before calling the flight agent."
    ),
    tools=[
        AgentTool(agent=kiwi_agent),     # nástroj = agent na lety
        AgentTool(agent=search_agent),   # nástroj = agent na hotely / stays
    ],
)
