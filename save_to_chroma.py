import json
import hashlib
import time
from pathlib import Path

import chromadb
import numpy as np

# Embedings
_embeddings = Path("embeddings/embedding_gemini-embedding-001_768.jsonl")

# Chroma Client
_client = chromadb.PersistentClient(path="./chroma_db")

# Collection
_collection = _client.get_or_create_collection(
    name="langgraph_chainlit_embeddings", # Fix: langgarph_ to langgraph_
    metadata={"hnsw:space": "cosine"}
    )

print("Saving to chroma db...")

def _clean_metadata(metadata: dict) -> dict:
    return {
        k: v for k, v in metadata.items()
        if isinstance(v, (str, int, float, bool))
    } or {"source": "unknown"}

_record = []
with _embeddings.open("r", encoding="utf-8") as f:
    for line in f:
        if not line.strip(): # Skip empty lines
            continue
        line = json.loads(line)
        vec = np.array(line.get("embedding"), dtype=np.float32)
        vec = (vec / np.maximum(np.linalg.norm(vec), 1e-12)).tolist()

        _record.append({
            "id": line.get("id"),
            "page_content": line.get("page_content"),
            "metadata": _clean_metadata(line.get("metadata")), # chroma db rejects lists so clean metadata
            "embedding": vec
        })

_start_time = time.perf_counter()
for chunk in _record:
    page_content = chunk.get("page_content")
    vec = chunk.get("embedding")
    fp = chunk.get("id")
    metadata = chunk.get("metadata")

    # Using update or insert (upsert)
    _collection.upsert(
        ids=[fp],
        embeddings=[vec],
        metadatas=[metadata],
        documents=[page_content]
    )

_elapsed = ((time.perf_counter()) - _start_time) / 60 # minutes
print(f"Saved to chroma db: {_collection.count()} Est Time: {_elapsed:.4f}")