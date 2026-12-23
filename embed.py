from pathlib import Path
import hashlib
import time
import json

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from dotenv import load_dotenv

load_dotenv()

# configs
EMBEDDING_MODEL = "gemini-embedding-001"
OUTPUT_DIMENSIONALITY = 768
BATCH_SIZE = 10
TEST_LIMIT = False
PAUSE_LIMIT = 5

# Files
CHUNK_FILE = Path("chunks/chunks.jsonl")
EMBED_FILE = Path(f"embeddings/embedding_{EMBEDDING_MODEL}_{OUTPUT_DIMENSIONALITY}.jsonl")
EMBED_FILE.parent.mkdir(parents=True, exist_ok=True)

# fingerprint
def fingerprint(page_content):
    return hashlib.sha256(page_content.encode("utf-8")).hexdigest()[:32]

embedding_ids = set()
if EMBED_FILE.exists():
    with EMBED_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                embedding_ids.add(json.loads(line).get("id"))

chunks = []
with CHUNK_FILE.open("r", encoding="utf-8") as f:
    for line in f:
        line = json.loads(line)
        record = {
            "page_content": line.get("page_content", ""),
            "metadata": line.get("metadata", {})
        }
        chunks.append(record)

todo = {}

for chunk in chunks:
    page_content = chunk.get("page_content", "")
    if len(page_content) < 30:
        continue

    fp = fingerprint(page_content)
    metadata = chunk.get("metadata", {})

    if fp not in embedding_ids and fp not in todo:
        todo[fp] = {"id": fp, "page_content": page_content, "metadata": metadata}

data = list(todo.values())

if not data:
    print("Nothing found to embed.")
    raise SystemExit

if TEST_LIMIT:
    data = data[:TEST_LIMIT]

tokens = sum([len(content.get("page_content")) for content in chunks]) // 4 # Roughly 4 charaters = 1 token
batches = range(0, len(data), BATCH_SIZE)
num_batches = len(batches)

print("EST Tokens:", tokens, "Chunks:", len(chunks), "Batches:", num_batches)
user_input = input("Allow? (y/n): ")

if user_input == 'n':
    print("Exit.")
    raise SystemExit

embed = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, output_dimensionality=OUTPUT_DIMENSIONALITY)

with EMBED_FILE.open("a", encoding="utf-8") as file:
    for i, START in enumerate(batches, start=1):
        batch = data[START: START + BATCH_SIZE]
        texts = [text["page_content"] for text in batch]

        start = time.perf_counter()
        try:
            embed_docs = embed.embed_documents(texts, batch_size=BATCH_SIZE)
        except Exception as e:
            print("Error:", str(e))
        elapsed = ((time.perf_counter()) - start)/60 # min

        for item, vec in zip(batch, embed_docs):
            record = {
                "id": item["id"],
                "page_content": item["page_content"],
                "metadata": item["metadata"],
                "embedding": vec
            }

            file.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"[DONE] Batch {i}/{num_batches} EST Time: {elapsed:.4f} min")
        if i < num_batches:
            time.sleep(PAUSE_LIMIT)








