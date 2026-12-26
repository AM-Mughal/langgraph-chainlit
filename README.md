# LangGraph-Chainlit ChatLLM
 
A chat assistant that answers questions, built with LangGraph and Chainlit.
 
<!-- Add demo GIF: ![Demo](docs/demo.gif) -->
 
## Features
 
- **Corrective RAG:** retrieves passages, grades their relevance, and rewrites the query when nothing useful is found.
- **Supervisor and subagent:** the main agent delegates GitHub work to a subagent (given only a few tools, for learning purposes).
- **MCP tools:** connects to an online MCP server.
- **Human approval:** sensitive tool calls pause until the user approves them.
- **Persistence:** chat history and graph state are stored in PostgreSQL, and embeddings in ChromaDB.
- **Long conversations:** older messages are summarized to save context.
 
## Architecture
 
```mermaid
flowchart TD
    U["User"] --> C["Chainlit UI"]
    C --> M["Main agent"]
    M --> H{"Sensitive tool?"}
    H -->|Yes| A["Human approval"]
    A --> L["Local / MCPs / sensitive tools"]
    H -->|No| L
    M --> R["CRAG tool"]
    M --> G["GitHub subagent"]
    G --> S["GitHub MCP - read-only"]
    R --> V[("ChromaDB")]
    M --> P[("PostgreSQL")]
```
 
## Technologies
 
Python, LangGraph, LangChain, Chainlit, Gemini, ChromaDB, PostgreSQL, Docker and MCP.
 
## Setup
 
### Prerequisites
 
- Python 3.13
- Docker
 
### 1. Install
 
```powershell
git clone https://github.com/AM-Mughal/langgraph-chainlit.git
cd langgraph-chainlit
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If running `.\.venv\Scripts\Activate.ps1` gives error run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` and try again.
 
<details>
<summary><b>Main packages</b></summary>
 
```text
chainlit==2.12.0
chromadb==1.5.9
langchain==1.4.8
langchain-chroma==1.1.0
langchain-core==1.7.4
langchain-google-genai==4.4.2
langchain-mcp-adapters==0.3.2
langchain-pymupdf4llm==1.28.0
langchain-text-splitters==1.1.3
langgraph==1.2.19
langgraph-checkpoint==4.3.1
langgraph-checkpoint-postgres==3.2.1
langgraph-checkpoint-sqlite==3.1.3
langgraph-prebuilt==1.1.1
numpy==2.5.4
psycopg[binary]==3.3.9
psycopg-pool==3.3.3
pydantic==2.14.2
python-dotenv==1.2.4
```
 
</details>
 
### 2. Set up PostgreSQL
 
Replace each placeholder in square brackets:
 
| Placeholder | Description |
|---|---|
| `[container_name]` | Name of the container, e.g. `langgraph-chainlit` |
| `[postgres_user]` | PostgreSQL username |
| `[postgres_password]` | PostgreSQL password |
| `[database_name]` | Database name |
| `[postgres_image]` | PostgreSQL image. `pgvector/pgvector:pg17` |
 
```powershell
docker run --name [container_name] -e POSTGRES_USER=[postgres_user] -e POSTGRES_PASSWORD=[postgres_password] -e POSTGRES_DB=[database_name] -p 127.0.0.1:5432:5432 -d [postgres_image]
```
 
### 3. Create the chat history tables
 
**Step 1:** Create a file named `schema.sql` if not already exists in the project root and add the schema below to it.
 
<details>
<summary><b>Show SQL schema</b></summary>
 
```sql
CREATE TABLE IF NOT EXISTS users (
    "id" UUID PRIMARY KEY,
    "identifier" TEXT NOT NULL UNIQUE,
    "metadata" JSONB NOT NULL,
    "createdAt" TEXT
);
 
CREATE TABLE IF NOT EXISTS threads (
    "id" UUID PRIMARY KEY,
    "createdAt" TEXT,
    "name" TEXT,
    "userId" UUID,
    "userIdentifier" TEXT,
    "tags" TEXT[],
    "metadata" JSONB,
    FOREIGN KEY ("userId") REFERENCES users("id") ON DELETE CASCADE
);
 
CREATE TABLE IF NOT EXISTS steps (
    "id" UUID PRIMARY KEY,
    "name" TEXT NOT NULL,
    "type" TEXT NOT NULL,
    "threadId" UUID NOT NULL,
    "parentId" UUID,
    "streaming" BOOLEAN NOT NULL,
    "waitForAnswer" BOOLEAN,
    "isError" BOOLEAN,
    "metadata" JSONB,
    "tags" TEXT[],
    "input" TEXT,
    "output" TEXT,
    "createdAt" TEXT,
    "command" TEXT,
    "start" TEXT,
    "end" TEXT,
    "generation" JSONB,
    "showInput" TEXT,
    "language" TEXT,
    "indent" INT,
    "defaultOpen" BOOLEAN,
    "autoCollapse" BOOLEAN,
    "modes" JSONB,
    FOREIGN KEY ("threadId") REFERENCES threads("id") ON DELETE CASCADE
);
 
CREATE TABLE IF NOT EXISTS elements (
    "id" UUID PRIMARY KEY,
    "threadId" UUID,
    "type" TEXT,
    "url" TEXT,
    "chainlitKey" TEXT,
    "name" TEXT NOT NULL,
    "display" TEXT,
    "objectKey" TEXT,
    "size" TEXT,
    "page" INT,
    "language" TEXT,
    "forId" UUID,
    "mime" TEXT,
    "props" JSONB,
    FOREIGN KEY ("threadId") REFERENCES threads("id") ON DELETE CASCADE
);
 
CREATE TABLE IF NOT EXISTS feedbacks (
    "id" UUID PRIMARY KEY,
    "forId" UUID NOT NULL,
    "threadId" UUID NOT NULL,
    "value" INT NOT NULL,
    "comment" TEXT,
    FOREIGN KEY ("threadId") REFERENCES threads("id") ON DELETE CASCADE
);
```
 
</details>
 
> [!IMPORTANT]
> Make sure the `autoCollapse` column in the `steps` table exists with type `BOOLEAN`. Otherwise, AI messages disappear when you switch between chats.
 
Schema: [official Chainlit docs](https://docs.chainlit.io/data-layers/sqlalchemy).

**Step 2:**
Open a cmd, then run the following command:
 
```cmd
docker exec -i [container_name] psql -U [postgres_user] -d [database_name] < schema.sql

```
or powershell
```powershell
Get-Content schema.sql | docker exec -i [container_name] psql -U [postgres_user] -d [database_name]
```
 
### 4. Configure environment variables
 
Create a `.env` file:
 
```env
GOOGLE_API_KEY=
DATABASE_URL=postgresql://[username]:[password]@127.0.0.1:5432/[database]
GITHUB_PERSONAL_ACCESS_TOKEN=
CHAINLIT_AUTH_SECRET=
TAVILY_API_KEY=
```

Run `chainlit create-secret` command for `CHAINLIT_AUTH_SECRET`. Use `127.0.0.1` instead of `localhost` otherwise you'll get error: None type has no attribute .astream().
 
### 5. Run
 
Put your PDFs in `pdfs/`, then index them and start the app. Make sure container created in `2. Set up PostgreSQL` is running before `chainlit run app.py` command:
 
```powershell
python chunking.py
python embeddings.py
python to_chroma.py
chainlit run app.py
```

**Demo user login credentials**: Username `admin` and Password `admin`.
 
## Video

https://github.com/user-attachments/assets/1e4cd671-9dd7-4069-9762-f8d2ce8ba7c6

 
## Limitations

- Retrieval accuracy has not been formally evaluated yet.
- Upload file button is not added, do manual chunking, embedding and save to chroma_db using scripts (In `5. Run` Step).
 
