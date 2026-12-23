import os
import asyncio
from typing import TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
from langgraph.graph import StateGraph,  START, END
from langgraph.types import RetryPolicy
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
_rewrite_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", timeout=15, max_retries=3)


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
    retries: int
    k: int

# Nodes
async def _retrieval(state: CRAGSchema):
    results = await _vectorstore.asimilarity_search_with_score(query=state["query"], k=max(1, min(5, state["k"])))
    docs = [doc for doc, _ in results] # _ = similarity score
    print(f"[Retrieved]        {len(docs)}/{state['k']}")
    return {"documents": docs}

async def _grader(state: CRAGSchema):

    docs = state["documents"]
    passages = "\n\n".join([f"Passage: {i}\nSource: (File: {os.path.basename(doc.metadata.get('source'))}, Page: {doc.metadata.get("page")})\nContent: {doc.page_content}" for i, doc in enumerate(docs, start=1)])

    prompt = (
        "You will compare the question with the passages. Each Passage has its own number. "
        "Your job is to compare question against each passage and determine that those passages "
        "contain the useful information required to answer the given question. Return the relevant "
        "passages ids. Return Empty list if no useful passages found.\n"
        f"Question: {state['question']}\n"
        f"Passages: {passages}\n"
    )
    
    result = await _grader_llm.ainvoke(prompt)

    if result is None:
        relevant_docs_ids = range(1, len(docs) + 1)
    else:
        relevant_docs_ids = result.relevant_docs_ids

    relevant = [docs[id - 1] for id in relevant_docs_ids if 1 <= id <= len(docs)]
    print(f"[RELEVANT]        {len(relevant)}/{len(docs)}")
    return {"relevant": relevant}

async def _rewrite(state: CRAGSchema):
    prompt = (
        "Rephrase a search query for document retrieval. You are NOT answering the question.\n"
        "Rules:\n"
        "- Never add names, places, numbers, dates or facts that are not in the QUESTION.\n"
        "- Do not guess what the answer might be.\n"
        "- You may only swap words for synonyms, expand abbreviations, "
        "or use the wording a formal document would use for the same concept.\n"
        "Example: 'How much money did the company make?' -> "
        "'company total revenue and net income'\n"
        "Output only the query.\n\n"
        f"QUESTION: {state['question']}\n"
        f"PREVIOUS QUERY: {state['query']}"
    )

    result = await _rewrite_llm.ainvoke(prompt)
    text = result.content if isinstance(result.content, str) else result.text
    retries = state.get("retries", 0)
    print(f"[REWRITE]        {text} - Retries: {retries + 1}/3")
    return {"query": str(text).strip(), "retries": retries + 1}

def _tools_condition(state: CRAGSchema):
    if state.get("relevant"):
        return END
    if state.get("retries", 0) >= 3:
        return END
    return "rewrite"

# Graph
_graph = StateGraph(CRAGSchema)
_graph.add_node(
    "retrieval", 
    _retrieval,
    retry_policy=RetryPolicy(
    max_attempts=4,
    initial_interval=2.0,
    backoff_factor=2.0,
    retry_on=GoogleGenerativeAIError
    )
)
_graph.add_node(
    "grader",
    _grader,
    retry_policy=RetryPolicy(
    max_attempts=4,
    initial_interval=2.0,
    backoff_factor=2.0,
    retry_on=GoogleGenerativeAIError
)
)
_graph.add_node(
    "rewrite",
    _rewrite,
    retry_policy=RetryPolicy(
        max_attempts=4,
        initial_interval=2.0,
        backoff_factor=2.0,
        retry_on=GoogleGenerativeAIError
    )
)

_graph.add_edge(START, "retrieval")
_graph.add_edge("retrieval", "grader")
_graph.add_conditional_edges("grader", _tools_condition, ["rewrite", END])
_graph.add_edge("rewrite", "retrieval")

crag = _graph.compile()

async def main():

    '''query = "What is the capital of PAKISTAN?"

    results = await crag.ainvoke({"query": query, "question": query, "k": 3})

    # Retrieved
    print("Retrieved: ")
    docs = results["documents"]
    for i, doc in enumerate(docs, start=1):
        print(f"Doc {i} - (Source: {doc.metadata.get('source')}, Page: {doc.metadata.get('page')})")

    # Relevant
    print("Relevant: ")
    docs = results["relevant"]
    for i, doc in enumerate(docs, start=1):
        print(f"Doc {i} - (Source: {doc.metadata.get('source')}, Page: {doc.metadata.get('page')})")'''

if __name__ == "__main__":
    asyncio.run(main())



