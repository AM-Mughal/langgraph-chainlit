from typing import TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.graph import StateGraph,  START, END
from langchain_core.documents import Document
from langchain_chroma import Chroma

from dotenv import load_dotenv

load_dotenv()


# LLMs
_embedding_function = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", output_dimensionality=768)

# Vector Store
_vectorstore = Chroma(
    collection_name="langgraph_chainlit_embeddings",
    embedding_function=_embedding_function,
    persist_directory="./chroma_db",
)

class CRAGSchema(TypedDict):
    query: str
    documents: list[Document]
    k: int

# Nodes
def _retrieval(state: CRAGSchema):
    results = _vectorstore.similarity_search_with_score(query=state["query"], k=max(1, min(5, state["k"])))
    docs = [doc for doc, _ in results] # _ = similarity score
    print(f"[Retrieved]        {len(docs)}/{state['k']}")
    return {"documents": docs}

# Graph
_graph = StateGraph(CRAGSchema)
_graph.add_node("retrieval", _retrieval)

_graph.add_edge(START, "retrieval")
_graph.add_edge("retrieval", END)

crag = _graph.compile()

def main():
    results = crag.invoke({"query": "What is the net income of pepsico in year 2022", "k": 3})
    docs = results["documents"]
    for i, doc in enumerate(docs, start=1):
        print(f"Doc {i} - (Source: {doc.metadata.get('source')}, Page: {doc.metadata.get('page')})")

if __name__ == "__main__":
    main()



