import asyncio
import json
import os
import sys
from pathlib import Path

# Windows: mcp_use logs use emoji; avoid UnicodeEncodeError on cp1252 consoles
# if sys.platform == "win32":
#     for stream in (sys.stdout, sys.stderr):
#         if hasattr(stream, "reconfigure"):
#             stream.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from mcp_use import MCPAgent, MCPClient


async def main():
    load_dotenv()

    # Load MCP config
    config_path = Path(__file__).parent / "playwright_mcp.json"
    with open(config_path, "r") as f:
        config = json.load(f)

    client = MCPClient.from_dict(config)

    # LLM setup (Azure OpenAI)
    api_key = os.getenv("API_KEY") or os.getenv("AZURE_OPENAI_API_KEY")
    endpoint = os.getenv("ENDPOINT_URL") or os.getenv("AZURE_OPENAI_ENDPOINT")
    deployment = os.getenv("DEPLOYMENT_NAME") or os.getenv("AZURE_OPENAI_DEPLOYMENT")
    api_version = os.getenv("API_VERSION", "2025-01-01-preview")

    if not api_key or not endpoint or not deployment:
        raise RuntimeError(
            "Missing Azure settings. Set API_KEY (or AZURE_OPENAI_API_KEY), "
            "ENDPOINT_URL (or AZURE_OPENAI_ENDPOINT), and DEPLOYMENT_NAME (or AZURE_OPENAI_DEPLOYMENT)."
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
        max_steps=40
    )

    # 🔥 FULL AI QA PROMPT
    qa_prompt = """
You are an expert QA automation engineer.

Your job:
1. Understand the scenario
2. Break into steps
3. Execute using browser tools
4. Validate expected result
5. If something fails, retry once
6. Finally return PASS or FAIL with reason

Rules:
- Always use browser tools for actions
- Wait for page to load before actions
- Be step-by-step and clear

Scenario:
Open https://www.google.com
Search for "iphone 15 price"
Verify that search results are displayed

Output format:
Step-by-step actions
Final Result: PASS or FAIL
Reason:
"""

    print("\n🚀 Running QA Agent...\n")

    result = await agent.run(qa_prompt)

    print("\n================ RESULT ================\n")
    print(result)


if __name__ == "__main__":
    asyncio.run(main())