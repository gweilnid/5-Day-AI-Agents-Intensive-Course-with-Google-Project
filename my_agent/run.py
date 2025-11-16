# my_agent/run.py
import asyncio

from google.adk.runners import InMemoryRunner
from google.adk.plugins.logging_plugin import LoggingPlugin

from agent import root_agent


async def main():
    runner = InMemoryRunner(
        agent=root_agent,
        plugins=[
            LoggingPlugin(),
        ],
    )

    print("🚀 Running travel_coordinator with LoggingPlugin...\n")

    user_query = (
        "Find me a round trip from Prague to Barcelona, "
        "departing 17.12.2025 and returning 25.12.2025, for 2 people. "
        "I prefer cheaper options."
    )

    print(f"USER: {user_query}\n")

    response = await runner.run_debug(user_query)

    print("\n================= FINAL RESPONSE =================\n")
    print(response)


if __name__ == "__main__":
    asyncio.run(main())
