from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END, MessagesState

# Loading env variables
load_dotenv()


# LLMs
def _return_llms():

    llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")
    #llm_with_tools = llm.bind_tools(tools)

    return llm

_llm = _return_llms()

# ------------------------------------------------ Workflows

def _create_workflow(llm):
    # LLM State
    class LLMState(MessagesState):
        pass


    # Chat Node -------------------
    async def chat_node(state: LLMState):

        response = await llm.ainvoke(state["messages"])

        return {"messages": [response]}

    # Graph
    graph = StateGraph(LLMState)

    # Add Nodes
    graph.add_node("chat_node", chat_node)

    # Add Edges
    graph.add_edge(START, "chat_node")
    graph.add_edge("chat_node", END)

    # Return compiled graph
    return graph.compile()

workflow = _create_workflow(_llm)











