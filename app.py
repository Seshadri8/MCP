import asyncio
import json
import os
import sys
from pathlib import Path

# Windows: default console encoding (cp1252) can't print emoji in mcp_use logs
if sys.platform == "win32":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from mcp_use import MCPAgent, MCPClient


async def main():
    load_dotenv()

    # MCP config
    config_path = Path(__file__).parent / "playwright_mcp.json"
    with open(config_path, "r") as f:
        config = json.load(f)

    client = MCPClient.from_dict(config)

    # Azure OpenAI (LangChain) — env keys must be unquoted in .env (e.g. API_KEY=..., not "API_KEY"=...)
    api_key = os.getenv("API_KEY") or os.getenv("AZURE_OPENAI_API_KEY")
    endpoint = os.getenv("ENDPOINT_URL") or os.getenv("AZURE_OPENAI_ENDPOINT")
    deployment = os.getenv("DEPLOYMENT_NAME") or os.getenv("AZURE_OPENAI_DEPLOYMENT")
    api_version = os.getenv("API_VERSION", "2025-01-01-preview")

    if not api_key or not endpoint or not deployment:
        raise RuntimeError(
            "Missing Azure settings. Set API_KEY (or AZURE_OPENAI_API_KEY), "
            "ENDPOINT_URL (or AZURE_OPENAI_ENDPOINT), and DEPLOYMENT_NAME (or AZURE_OPENAI_DEPLOYMENT). "
            'In .env use lines like API_KEY=your_key — do not wrap the variable name in quotes.'
        )

    llm = AzureChatOpenAI(
        azure_endpoint=endpoint,
        api_key=api_key,
        azure_deployment=deployment,
        api_version=api_version,
        temperature=0.7,
    )

    # MCP Agent
    agent = MCPAgent(
        llm=llm,
        client=client,
        max_steps=30
    )

    user_input = input("Enter your input: ")
    result = await agent.run(user_input)
    print("\nResult:", result)


if __name__ == "__main__":
    asyncio.run(main())