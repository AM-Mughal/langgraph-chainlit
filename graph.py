from dotenv import load_dotenv
from typing import Literal

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import RemoveMessage, HumanMessage, AIMessage, ToolMessage, SystemMessage
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, START, END, MessagesState

from mcp_tools import get_tools
from crag_tool import crag_tool
from github_subagent import build_github_subagent

# Loading env variables
load_dotenv()

def _format_messages(messages) -> str:
    lines = []
    for m in messages:
        if isinstance(m, HumanMessage):
            lines.append("User: " + str(m.text))
        elif isinstance(m, AIMessage):
            if isinstance(m.content, str) and m.content:
                lines.append("AI: " + str(m.content))
            elif isinstance(m.content, list) and m.content:
                for item in m.content_blocks:
                    if item.get("type") == "text":
                        lines.append("AI: " + str(item.get("text")))
            if m.tool_calls:
                for tc in m.tool_calls:
                    lines.append(
                        "Tool Call -> " + "Tool: " + str(tc["name"]) + " Args: " + str(tc["args"]) + " Id: " + str(tc["id"])
                    )
        elif isinstance(m, ToolMessage):
            lines.append("Tool Result -> " + "Tool: " + str(m.name) + " Result: " + str(m.content)[:300] + " tool_call_id: " + str(m.tool_call_id))

    return "\n".join(lines)

# ------------------------------------------------ Workflows

async def create_workflow(checkpointer):

    # Tools
    tools = await get_tools()
    tools = tools + [crag_tool]

    # Bug: Passing Sensitive tool e.g., get_file_contents to github_subagent causes multiple approvals
    # because github_subagent is stateless (no checkpointer) causing the graph to run from start resulting
    # asking for approval again and again.
    # Fix: Keeping sensitive tools only for main (supervisor) agent.
    subagent_github_names = {"search_repositories", "search_code"}
    github_subagent_tools = [t for t in tools if t.name in subagent_github_names]
    main_tools = [t for t in tools if t.name not in subagent_github_names]
    tools = main_tools + [build_github_subagent(github_subagent_tools)]

    # LLMs
    def _return_llms(tools):

        llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", thinking_level="medium", include_thoughts=True)
        llm_summarizer = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", thinking_level="minimal")
        llm_with_tools = llm.bind_tools(tools)

        return llm, llm_summarizer, llm_with_tools

    _, _llm_summarizer, _llm_with_tools = _return_llms(tools)

    # LLM State
    class LLMState(MessagesState):
        summary: str

    # Summarizer Node -------------------
    async def summarizer(state: LLMState):

        summary = state.get("summary", "")
        messages = state.get("messages", [])

        cut = len(messages) - 50

        while cut > 0 and not isinstance(messages[cut], HumanMessage):
            cut -= 1

        if cut <= 0:
            return {}

        old_messages = messages[:cut]

        prompt = (
            "You maintain a summary of conversation between user and Ai.\n"
            "Merge the EXISTING SUMMARY with NEW MESSAGES into one updated summary.\n"
            "Keep: user's name and personal details, preferences, goals, decisions, key facts,"
            "important tool results and unfinished tasks.\n"
            "Drop: greetings, filler, and anything no longer relevant.\n"
            "Be concise (under 200 words). Output only the summary text.\n\n"
            f"EXISTING summary:\n{state.get('summary', '')}\n\n"
            f"NEW MESSAGES:\n{_format_messages(old_messages)}\n\n"
        )

        response = await _llm_summarizer.ainvoke(prompt)

        remove_messages = [
            RemoveMessage(id=m.id) for m in old_messages
        ]

        return {"summary": response.content, "messages": remove_messages} if isinstance(response.content, str) else {"summary": response.text, "messages": remove_messages}

    # Chat Node -------------------
    async def chat_node(state: LLMState):

        summary = state.get("summary", "")

        system_prompt = "You are helpfull AI Assistant.\n"
        
        if summary:
            system_prompt += (
                "\n\nSUMMARY OF EARLIER CONVERSATION "
                "(older messages were removed to save context; treat this as known"
                " context):\n"
                f"{summary}\n\n"
            )

        response = await _llm_with_tools.ainvoke(
            [SystemMessage(content=system_prompt)] + state["messages"]
        )

        return {"messages": [response]}

    # Router
    def route(state: LLMState) -> Literal["tools", "summarizer", "__end__"]:
        messages = state.get("messages", [])

        if messages[-1].tool_calls:
            return "tools"

        if len(messages) > 70:
            return "summarizer"

        return END

    # Graph
    graph = StateGraph(LLMState)

    # Add Nodes
    graph.add_node("chat_node", chat_node)
    graph.add_node("summarizer", summarizer)
    graph.add_node("tools", ToolNode(tools))

    # Add Edges
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", route, ["tools", "summarizer", END])
    graph.add_edge("tools", "chat_node")
    graph.add_edge("summarizer", END)

    # Return compiled graph
    return graph.compile(checkpointer=checkpointer)











