from pathlib import Path
import hashlib
import time
import json

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from dotenv import load_dotenv

load_dotenv()

# configs
_EMBEDDING_MODEL = "gemini-embedding-001"
_OUTPUT_DIMENSIONALITY = 768
_BATCH_SIZE = 10
_TEST_LIMIT = False
_PAUSE_LIMIT = 5

# Files
_CHUNK_FILE = Path("chunks/chunks.jsonl")
_EMBED_FILE = Path(f"embeddings/embedding_{_EMBEDDING_MODEL}_{_OUTPUT_DIMENSIONALITY}.jsonl")
_EMBED_FILE.parent.mkdir(parents=True, exist_ok=True)

# fingerprint
def _fingerprint(page_content):
    return hashlib.sha256(page_content.encode("utf-8")).hexdigest()[:32]

_embedding_ids = set()
if _EMBED_FILE.exists():
    with _EMBED_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                _embedding_ids.add(json.loads(line).get("id"))

_chunks = []
with _CHUNK_FILE.open("r", encoding="utf-8") as f:
    for line in f:
        line = json.loads(line)
        record = {
            "page_content": line.get("page_content", ""),
            "metadata": line.get("metadata", {})
        }
        _chunks.append(record)

_todo = {}

for chunk in _chunks:
    page_content = chunk.get("page_content", "")
    if len(page_content) < 30:
        continue

    fp = _fingerprint(page_content)
    metadata = chunk.get("metadata", {})

    if fp not in _embedding_ids and fp not in _todo:
        _todo[fp] = {"id": fp, "page_content": page_content, "metadata": metadata}

_data = list(_todo.values())

if not _data:
    print("Nothing found to embed.")
    raise SystemExit

if _TEST_LIMIT:
    _data = _data[:_TEST_LIMIT]

_tokens = sum([len(content.get("page_content")) for content in _chunks]) // 4 # Roughly 4 charaters = 1 token
_batches = range(0, len(_data), _BATCH_SIZE)
_num_batches = len(_batches)

print("EST Tokens:", _tokens, "Chunks:", len(_chunks), "Batches:", _num_batches)
_user_input = input("Allow? (y/n): ")

if _user_input == 'n':
    print("Exit.")
    raise SystemExit

_embed = GoogleGenerativeAIEmbeddings(model=_EMBEDDING_MODEL, output_dimensionality=_OUTPUT_DIMENSIONALITY)
_total_time = 0
with _EMBED_FILE.open("a", encoding="utf-8") as file:
    for i, START in enumerate(_batches, start=1):
        batch = _data[START: START + _BATCH_SIZE]
        texts = [text["page_content"] for text in batch]

        start = time.perf_counter()
        try:
            embed_docs = _embed.embed_documents(texts, batch_size=_BATCH_SIZE)
        except Exception as e:
            print("Error:", str(e))
            break
        elapsed = ((time.perf_counter()) - start)/60 # min
        _total_time += elapsed

        for item, vec in zip(batch, embed_docs):
            record = {
                "id": item["id"],
                "page_content": item["page_content"],
                "metadata": item["metadata"],
                "embedding": vec
            }

            file.write(json.dumps(record, ensure_ascii=False) + "\n")

        file.flush()

        print(f"[DONE] Batch {i}/{_num_batches} EST Time: {elapsed:.4f} min")
        if i < _num_batches:
            time.sleep(_PAUSE_LIMIT)

print("Done.", f"({_total_time:.4f} min)")








