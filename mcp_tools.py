import os
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient

# Load .env variables
load_dotenv()

# Allowed Tools
_ALLOWED_TOOLS = [
    "search_repositories",
    "search_code",
    "get_file_contents"
]

# MCP Client
_mcp_client = MultiServerMCPClient({
    "github": {
        "transport": "http",
        "url": "https://api.githubcopilot.com/mcp/",
        "headers": {
            "Authorization": f"Bearer {os.environ["GITHUB_PERSONAL_ACCESS_TOKEN"]}"
        }
    }
})

async def get_tools():

    mcp_tools = await _mcp_client.get_tools()

    tools = [t for t in mcp_tools if t.name in _ALLOWED_TOOLS]

    return tools

