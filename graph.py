from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END, MessagesState


from dotenv import load_dotenv

# Loading env variables
load_dotenv()


# LLMs
def return_llms():

    llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")
    #llm_with_tools = llm.bind_tools(tools)

    return llm

llm = return_llms()

# ------------------------------------------------ Workflows

def create_workflow():
    # LLM State
    class LLMState(MessagesState):
        pass


    # Chat Node -------------------
    def chat_node(state: LLMState):

        response = llm.invoke(state["messages"])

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











