import os

from pydantic import BaseModel, Field
from crag_subgraph import crag
from langchain_core.tools import StructuredTool

# CRAG Schema
class CRAGSchema(BaseModel):
    query: str = Field(description=(
        "A short, specific search query to search local database for information."
    ))
    k: int = Field(description="Max number of documents to relevant documents to return. Min: 1, Max 5.", default=3, le=5, ge=1)

async def _CRAG_func(query: str, k: int = 3):
    results = await crag.ainvoke({"query": query, "question": query, "k": k, "retries": 0})
    docs = []

    if not results["relevant"]:
        return "No relevant documents found."
    
    for i, doc in enumerate(results["relevant"], start=1):
        source = os.path.basename(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page")
        page = page + 1 if isinstance(page, int) else "?"
        page_content = str(doc.page_content)
        page_content = page_content[:1000] + "....[TRUNCATED AT 1000 Characters]" if len(page_content) >= 1000 else page_content

        docs.append((
            f"Document: {i}\n"
            f"Source: (File: {source}, Page: {page})\n"
            f"Content: {page_content}"
        ))

    return f"Query used: {results["query"]}\n\n" + "\n\n".join(docs)

crag_tool = StructuredTool.from_function(
    coroutine=_CRAG_func,
    name="crag_tool",
    description=(
        "search_documents tool is deprecated. Use this crag_tool instead. "
        "Search the local documents (10-K filings, such as PepsiCo's 2022 report) "
        "and return passages that have been checked for relevance, with file name and page number. "
        "Use it for questions about a company's financials, business, risks, strategy or operations. "
        "If it says nothing relevant was found, the information is not in the documents. "
        "Do not use it for general knowledge or small talk. "
        "Original Query may be rewritten multiple times for broader search automatically in the tool. "
        "Though you can call this tool again if query is flase or searching other things but do not call "
        "this tool multiple times for same query because query is rewritten automatically in this tool "
        "for searching to maximize search retrievel. "
        "Always give reference (provided in results, source and page number) to user."
    ),
    args_schema=CRAGSchema
)

    
