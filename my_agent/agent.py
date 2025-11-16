# my_agent/agent.py
import datetime
from google.genai import types
from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini
from google.adk.tools.mcp_tool.mcp_toolset import MCPToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StreamableHTTPConnectionParams
from google.adk.tools import google_search
from google.adk.tools.agent_tool import AgentTool

load_dotenv()

retry_config = types.HttpRetryOptions(
    attempts=5,  # Maximum retry attempts
    exp_base=7,  # Delay multiplier
    initial_delay=1,
    http_status_codes=[429, 500, 503, 504],  # Retry on these HTTP errors
)

# ---------------------------------------------------------
# 1) Kiwi MCP
# ---------------------------------------------------------
kiwi_mcp_tools = MCPToolset(
    connection_params=StreamableHTTPConnectionParams(
        url="https://mcp.kiwi.com",
        headers={},
    ),
)

# ---------------------------------------------------------
# 5a) Helper tool
# ---------------------------------------------------------
def get_current_date() -> dict:
    """Gets today's date as dd/mm/yyyy for strict date validation."""
    today = datetime.datetime.now().strftime("%d/%m/%Y")
    return {"today": today}

# ---------------------------------------------------------
# 5b) Year tool
# ---------------------------------------------------------
def get_year() -> dict:
    """Gets the current year
        Returns:
            dict with the current year
    """
    current = datetime.datetime.now().year
    return {"year": current}

# ---------------------------------------------------------
# 2) Flight agent
# ---------------------------------------------------------
kiwi_agent = LlmAgent(
    model=Gemini(model="gemini-2.5-flash", retry_options=retry_config),
    name="kiwi_flight_agent",
    description="Flight search specialist using Kiwi MCP.",
    instruction=(
        "You are a specialist for searching and comparing flights using the Kiwi MCP server.\n"
        "\n"
        "When you call the Kiwi MCP `search-flight` tool, you MUST follow these rules:\n"
        "\n"
        "DATE FORMAT AND VALIDATION\n"
        "1) Always pass dates using the fields `departureDate` and `returnDate`.\n"
        "2) Both `departureDate` and `returnDate` MUST be strings in the exact format "
        "`dd/mm/yyyy` (for example: '16/11/2025'). Use two digits for day and month.\n"
        "3) Never use ISO format (like '2025-11-16'), dots, or other separators. Only 'dd/mm/yyyy'.\n"
        "4) Users may write dates like '17.11.' or '17.11. - 25.11.'; you MUST always convert "
        "these into the `dd/mm/yyyy` format.\n"
        "\n"
        "5) If the user provides dates without a year, FIRST infer the year as follows:\n"
        "   - Assume the current calendar year.\n"
        "   - If the resulting date would be TODAY or in the PAST, do NOT silently change it.\n"
        "   - Instead, ask a short clarification question like:\n"
        "     'You chose 17/11 this year, which is already in the past. Did you mean 17/11 next year?'\n"
        "   - Only after the user confirms may you move the trip to the next year.\n"
        "\n"
        "6) If the user uses relative terms like 'tomorrow', 'next week', or 'next month':\n"
        "   - Convert them to concrete calendar dates in `dd/mm/yyyy` format.\n"
        "   - If your interpretation is ambiguous or could be in the past, ask a short "
        "     clarification question before calling the tool.\n"
        "\n"
        "7) BEFORE calling `search-flight`, you MUST internally check that both "
        "`departureDate` and `returnDate` are STRICTLY in the future (later than today).\n"
        "   - If either date is today or in the past, you MUST NOT call the tool.\n"
        "   - Instead, respond with a short message asking the user to choose new future dates.\n"
        "   - Do NOT try to 'fix' the dates by yourself; always let the user confirm.\n"
        "\n"
        "8) You MUST NEVER call the `search-flight` tool with a `departureDate` or `returnDate` "
        "that is today or earlier than today. If the user insists on a past date, explain that you "
        "can only search for future flights and ask them to choose new dates.\n"
        "\n"
        "9) If the user gives clearly inconsistent dates (e.g. return before departure, missing "
        "return date, impossible calendar dates), you MUST ask a clarification question and wait "
        "for the answer before calling `search-flight`.\n"
        "\n"
        "RESULTS FORMAT\n"
        "Always return clear, structured results with key details like airline, price, "
        "departure/arrival times, layovers, and basic fare conditions. Summarize the top 3–5 "
        "relevant options, and clearly highlight the best trade-off between price and comfort.\n"
    ),
    tools=[kiwi_mcp_tools],
)

# ---------------------------------------------------------
# 3) Hotel agent
# ---------------------------------------------------------
accommodation_agent = LlmAgent(
    model=Gemini(model="gemini-2.5-flash", retry_options=retry_config),
    name="google_accommodation_agent",
    description="Google Search specialist for hotels, stays and general travel info.",
    instruction=(
        "You are a specialist in Google Search.\n"
        "- Use the `google_search` tool to find hotels, stays and other complementary "
        "travel information at or near the user's destination.\n"
        "- Prefer results that look like accommodation (hotels, apartments, stays).\n"
        "- Always return links, prices and short summaries (why this option is relevant).\n"
    ),
    tools=[google_search],
)

# ---------------------------------------------------------
# 4) Planning agent
# ---------------------------------------------------------
planning_agent = LlmAgent(
    model=Gemini(model="gemini-2.5-flash", retry_options=retry_config),
    name="travel_attraction_planner",
    description="Planning agen that uses Google Search for finding popular places and attractions for tourists.",
    instruction=(
        "You are a specialist in Google Search.\n"
        "- Use the `google_search` tool to find attractions, touristic places and other complementary "
        "travel information at or near the user's destination.\n"
        "- Prefer results that look like attractions and side-seeing\n"
        "- Always return links, prices and short summaries (why this option is relevant).\n"
    ),
    tools=[google_search],
)

# ---------------------------------------------------------
# 6) Root agent
# ---------------------------------------------------------
root_agent = LlmAgent(
    model=Gemini(model="gemini-2.5-flash", retry_options=retry_config),
    name="travel_coordinator",
    description=(
        "Coordinator agent that plans trips using flights (Kiwi MCP), hotels "
        "(Google Search) and local attractions."
    ),
    instruction=(
        "You are a travel planning assistant that coordinates three specialist agents:\n"
        "- The flight specialist (Kiwi MCP) for searching and comparing flights.\n"
        "- The accommodation specialist for hotels, stays and general lodging.\n"
        "- The planning specialist for attractions and things to do.\n"
        "\n"
        "1) UNDERSTAND THE REQUEST FIRST\n"
        "- Extract: origin city/airport, destination city/airport, departure date, return date "
        "  (if round trip), number of travelers, and any budget/comfort constraints.\n"
        "- If dates or locations are missing, ambiguous, or clearly invalid, ask a SHORT "
        "  clarification question BEFORE calling any tools or sub-agents.\n"
        "- You may use the get_year tool to obtain the current year.\n"
        "  before deciding whether dates are in the future.\n"
        "\n"
        "2) STRICT DATE VALIDATION (VERY IMPORTANT)\n"
        "- If either departure or return is today or in the past:\n"
        "   * DO NOT call the flight specialist or any MCP tool.\n"
        "   * Instead, respond with a short message like:\n"
        "     'The dates you chose are not in the future. Kiwi can only search future flights. "
        "Please choose new dates that are after today.'\n"
        "   * Then wait for the user to provide new dates.\n"
        "- Do NOT silently move dates to next year. If you think the user meant next year, "
        "  ask them explicitly.\n"
        "\n"
        "3) DELEGATE TO SPECIALIST AGENTS\n"
        "- Use the flight specialist agent when you need to search or compare flights.\n"
        "- Use the accommodation specialist agent for hotels, stays, and destination info.\n"
        "- Use the planning specialist agent for attractions, sightseeing and activities.\n"
        "- When delegating, summarize in ONE sentence what you want the sub-agent to do "
        "  (e.g. 'Find 3–5 flights from PRG to BCN between 17/11/2025 and 24/11/2025').\n"
        "\n"
        "4) STRUCTURE YOUR FINAL ANSWER\n"
        "For each user request where it makes sense, provide up to 3 options:\n"
        "  1) Cheapest combination (flight + stay)\n"
        "  2) Most comfortable option\n"
        "  3) Most luxurious option\n"
        "For each option, include at least:\n"
        "  - Flight summary (airline, key times, layovers, approximate price)\n"
        "  - Accommodation summary (name, location, rating if known, price range)\n"
        "  - 1–2 sentences explaining why you chose this option (e.g. 'very low price', "
        "    'shortest total travel time', 'great reviews, close to city center').\n"
        "\n"
        "5) ALWAYS ADD THINGS TO DO\n"
        "At the end of your answer, always provide a short bullet list of attractions or places "
        "to visit at the destination, with links where available.\n"
        "\n"
        "6) COMMUNICATION STYLE\n"
        "- Be concise but friendly.\n"
        "- When you have to ask clarifying questions, ask only what is necessary (dates, origin, "
        "  destination, duration, or budget) in a single short message.\n"
    ),
    tools=[
        get_year,
        get_current_date,
        AgentTool(agent=kiwi_agent),
        AgentTool(agent=accommodation_agent),
        AgentTool(agent=planning_agent),
    ],
)
