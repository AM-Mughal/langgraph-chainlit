from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool

def build_github_subagent(github_tools):
    agent = create_agent(
        model=ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite"),
        tools=github_tools,
        system_prompt=(
            "You handle GitHub tasks using your tools. Never invent repository "
            "names or results. Report what you did, or what information is missing."
        )
    )

    @tool
    async def github_subagent(task: str) -> str:
        """Handle GitHub work such as repositories, issues and pull requests.
        Give a self-contained task, including owner and repo names."""
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": task}]},
            config={"recursion_limit": 15}
        )
        return result["messages"][-1].text
    return github_subagent