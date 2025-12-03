# test_mcp_server.py

import asyncio
from mcp import ClientSession
from mcp.client.sse import sse_client


async def check_mcp_server():
    async with sse_client("http://localhost:8000/sse") as streams:
        async with ClientSession(*streams) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("Available tools:")
            for t in tools.tools:
                print(f"- {t.name}: {t.description}")

            # Test add()
            result = await session.call_tool("add", arguments={"a": 4, "b": 6})
            print("\nResult of add(4, 6):")
            print(result.content[0].text)


if __name__ == "__main__":
    asyncio.run(check_mcp_server())
