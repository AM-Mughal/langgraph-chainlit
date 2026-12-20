import os
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient

# Load .env variables
load_dotenv()

# Allowed Tools
_ALLOWED_TOOLS = [
    "search_repositories",
    "search_code",
    "get_file_contents",
    
    "get_current_time",
    "generate_uuid",
    "hash_sha256",
    "verify_hash",
    "generate_random",
    "lookup_network",
    "list_timezones",
    "get_time_in_timezone",
    "convert_timezone",

    "list_calculators",
    "get_calculator_schema",
    "calculate"

]

# MCP Client
_mcp_client = MultiServerMCPClient({
    "github": {
        "transport": "http",
        "url": "https://api.githubcopilot.com/mcp/",
        "headers": {
            "Authorization": f"Bearer {os.environ["GITHUB_PERSONAL_ACCESS_TOKEN"]}"
        }
    },
    "aisense": {
        "transport": "http",
        "url": "https://aisenseapi.com/mcp"
    },
    "calculator": {
        "transport": "http",
        "url": "https://mcpcalc.com/api/v1/mcp",
    }
})

async def get_tools():

    mcp_tools = await _mcp_client.get_tools()

    tools = [t for t in mcp_tools if t.name in _ALLOWED_TOOLS]

    return tools

