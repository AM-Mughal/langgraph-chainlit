import os
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from interrupts import wrap_sensitive_tool

# Load .env variables
load_dotenv()

# Allowed Tools
_ALLOWED_TOOLS = [

    # Github
    "search_repositories",
    "search_code",
    "get_file_contents",

    # Aisense
    "get_current_time",
    "generate_uuid",
    "hash_sha256",
    "verify_hash",
    "generate_random",
    "lookup_network",
    "list_timezones",
    "get_time_in_timezone",
    "convert_timezone",

    # Mcpcalc
    "list_calculators",
    "get_calculator_schema",
    "calculate",
    "calculate_cas",

    # Tavily
    "tavily_search",
    "tavily_extract",

    # Sidetrip
    "geocode_place",
    "current_weather",
    "air_quality",


]

_SENSITIVE_TOOLS = [
    "lookup_network",
    "get_file_contents",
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
    },
    "tavily": {
        "transport": "http",
        "url": f"https://mcp.tavily.com/mcp/?tavilyApiKey={os.environ['TAVILY_API_KEY']}"
    },
    "weather": {
        "transport": "streamable_http",
        "url": "https://demo-weather.sidetrip.ai/mcp"
    },

})

async def get_tools():

    mcp_tools = await _mcp_client.get_tools()

    tools = [wrap_sensitive_tool(t) if t.name in _SENSITIVE_TOOLS else t for t in mcp_tools if t.name in _ALLOWED_TOOLS]

    return tools

