from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool

def build_github_subagent(github_tools):
    agent = create_agent(
        model=ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite"),
        tools=github_tools,
        system_prompt=(
            "You handle GitHub search tasks using your tools (searching repositories "
            "and code). Never invent repository names, file paths, or results. "
            "When file contents are needed, report the exact owner, repo, and file path "
            "so the main assistant can call get_file_contents directly. "
            "Report what you did, or what information is missing."
        )
    )

    @tool
    async def github_subagent(task: str) -> str:
        """Search GitHub repositories and code. Give a self-contained task,
        including owner and repo names when known. Does NOT read file contents directly;
        use get_file_contents after getting the owner, repo, and file path."""
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": task}]},
            config={"recursion_limit": 15}
        )
        return result["messages"][-1].text
    return github_subagent