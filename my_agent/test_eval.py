# my_agent/test_eval.py
import asyncio

from google.adk.runners import InMemoryRunner
from google.adk.plugins.logging_plugin import LoggingPlugin

from agent import root_agent


TEST_QUERIES = [
    "Find me flights from Prague to London on 20.12. and return 23.12. for 1 person.",
    "Plan a weekend trip from Prague to Rome around 15.03. there and 17.03. back.",
    "Find flights from Prague to Paris yesterday and return tomorrow.",
    "I want a 4-day trip from Prague to Amsterdam next month for 2 people.",
    "Plan a luxury 5-day trip from Prague to Dubai in January with comfortable flights and a 5-star hotel.",
]


async def run_single_test(runner: InMemoryRunner, query: str, idx: int):
    print(f"\n===== TEST {idx + 1} =====")
    print(f"USER: {query}\n")

    response = await runner.run_debug(query)

    print("AGENT RESPONSE:\n")
    print(response)
    print("\n==========================")


async def main():
    runner = InMemoryRunner(
        agent=root_agent,
        plugins=[LoggingPlugin()],
    )

    print("🧪 Running evaluation tests for travel_coordinator...\n")

    for idx, query in enumerate(TEST_QUERIES):
        await run_single_test(runner, query, idx)

    print("\n✅ All tests finished!\n")


if __name__ == "__main__":
    asyncio.run(main())
