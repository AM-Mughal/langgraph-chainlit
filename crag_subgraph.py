
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph,  START, END
from langchain_core.documents import Document

class CRAGSchema():
    pass

# Nodes
def retrieval(state: CRAGSchema):
    pass

# Graph
_graph = StateGraph(CRAGSchema)
_graph.add("retrieval", retrieval) # 

_graph.add_edge(START, "retrieval")
_graph.add_edge("retrieval", END)

crag = _graph.compile()





