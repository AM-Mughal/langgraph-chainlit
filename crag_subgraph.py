from typing import TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.graph import StateGraph,  START, END
from langchain_core.documents import Document
from langchain_chroma import Chroma
from pydantic import BaseModel, Field

from dotenv import load_dotenv

load_dotenv()

# Grader LLM Schema
class GraderSchema(BaseModel):
    relevant_docs_ids: list = Field(description=(
        "Ids/numbers of passanges that contain userfull information "
        "for answering the question. Return empty list if there are no usefull passages."
    ))

# LLMs
_embedding_function = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", output_dimensionality=768)
_grader_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", timeout=15, max_retries=3).with_structured_output(GraderSchema)

# Vector Store
_vectorstore = Chroma(
    collection_name="langgraph_chainlit_embeddings",
    embedding_function=_embedding_function,
    persist_directory="./chroma_db",
)

class CRAGSchema(TypedDict):
    query: str
    question: str
    documents: list[Document]
    relevant: list[Document]
    k: int

# Nodes
def _retrieval(state: CRAGSchema):
    results = _vectorstore.similarity_search_with_score(query=state["query"], k=max(1, min(5, state["k"])))
    docs = [doc for doc, _ in results] # _ = similarity score
    print(f"[Retrieved]        {len(docs)}/{state['k']}")
    return {"documents": docs}

def _grader(state: CRAGSchema):

    docs = state["documents"]
    passages = "\n\n".join([f"Passage: {i}\nSource: (File: {doc.metadata.get('source')}, Page: {doc.metadata.get("page")})\nContent: {doc.page_content}" for i, doc in enumerate(docs, start=1)])

    prompt = (
        "You will compare the question with the passages. Each Passage has its own number. "
        "Your job is to compare question against each passage and determine that those passages "
        "contain the useful information required to answer the given question. Return the relevant "
        "passages ids. Return Empty list if no useful passages found.\n"
        f"Question: {state['question']}\n"
        f"Passages: {passages}\n"
    )
    
    result = _grader_llm.invoke(prompt)

    if result is None:
        relevant_docs_ids = range(1, len(docs) + 1)
    else:
        relevant_docs_ids = result.relevant_docs_ids

    relevant = [docs[id - 1] for id in relevant_docs_ids if 1 <= id <= len(docs)]
    print(f"[RELEVANT]        {len(relevant)}/{len(docs)}")
    return {"relevant": relevant}

# Graph
_graph = StateGraph(CRAGSchema)
_graph.add_node("retrieval", _retrieval)
_graph.add_node("grader", _grader)

_graph.add_edge(START, "retrieval")
_graph.add_edge("retrieval", "grader")
_graph.add_edge("grader", END)

crag = _graph.compile()

def main():

    query = "What is the net income of pepsico in year 2022"

    results = crag.invoke({"query": query, "question": query, "k": 3})

    # Retrieved
    print("Retrieved: ")
    docs = results["documents"]
    for i, doc in enumerate(docs, start=1):
        print(f"Doc {i} - (Source: {doc.metadata.get('source')}, Page: {doc.metadata.get('page')})")

    # Relevant
    print("Relevant: ")
    docs = results["relevant"]
    for i, doc in enumerate(docs, start=1):
        print(f"Doc {i} - (Source: {doc.metadata.get('source')}, Page: {doc.metadata.get('page')})")


if __name__ == "__main__":
    main()



