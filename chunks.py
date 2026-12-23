import json
from pathlib import Path
import time

from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

PDF_DIRECTORY = Path("pdfs")
CHUNKS_FILE = Path("chunks/chunks.jsonl")
CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)

pdf_files = list(PDF_DIRECTORY.glob("*.pdf"))

# Splitter
splitter = RecursiveCharacterTextSplitter(Language.MARKDOWN, chunk_size=1000, chunk_overlap=100)

total_chunks = 0
total_time = 0

with CHUNKS_FILE.open("w", encoding="utf-8") as f:
    for file in pdf_files:
        print(f"[FILE]    {file.name}")
        num_chunks = 0
        elapsed = 0


        start_time = time.perf_counter()

        # Loader
        loader = PyMuPDF4LLMLoader(str(file), mode="page").lazy_load()

        # Chunking
        for page_doc in loader:
            chunks = splitter.split_documents([page_doc])

            for chunk in chunks:

                record = {
                    "page_content": chunk.page_content,
                    "metadata": chunk.metadata
                }

                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                num_chunks += 1
                total_chunks += 1

        end_time = time.perf_counter()
        elapsed = (end_time - start_time)/60 # minutes
        total_time += elapsed
        print(f"        - Chunking Done. ({num_chunks}) ({elapsed:.4f} min)")


print(f"Done. [Total Chunks: ({total_chunks}), Total Time: ({total_time:.4f} min)]")


        


