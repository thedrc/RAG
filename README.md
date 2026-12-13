# RAG Project — minimal, step-by-step

A minimal **Retrieval-Augmented Generation** (RAG) pipeline in Python. You load your own
documents, ask a question in natural language, and get back the most relevant passages,
plus an answer written by an LLM if you turn generation on.

Each step of the pipeline lives in its own folder under `src/`, so you can read the
project in the same order the data flows through it.

---

## Table of contents

1. [How RAG works (big picture)](#1-how-rag-works-big-picture)
2. [Project structure](#2-project-structure)
3. [Installation](#3-installation)
4. [Running the project](#4-running-the-project)
5. [The pipeline, step by step](#5-the-pipeline-step-by-step)
   - [Step 0 — Configuration & utilities](#step-0--configuration--utilities-srcutils)
   - [Step 1 — Ingestion](#step-1--ingestion-srcingestion)
   - [Step 2 — Chunking](#step-2--chunking-srcchunking)
   - [Step 3 — Embeddings](#step-3--embeddings-srcembeddings)
   - [Step 4 — Vector database](#step-4--vector-database-srcvectordb)
   - [Step 5 — Retrieval](#step-5--retrieval-srcretrieval)
   - [Step 6 — Prompt building](#step-6--prompt-building-srcprompts)
   - [Step 7 — LLM generation](#step-7--llm-generation-srcllm)
   - [Step 8 — API](#step-8--api-srcapi)
   - [Step 9 — Orchestration](#step-9--orchestration-mainpy)
   - [Step 10 — Tests](#step-10--tests-tests)
6. [Turning on the LLM](#6-turning-on-the-llm)
7. [Configuration reference](#7-configuration-reference)
8. [Troubleshooting](#8-troubleshooting)
9. [Limits of this version and next steps](#9-limits-of-this-version-and-next-steps)

---

## 1. How RAG works (big picture)

An LLM only knows what it learned during training. It knows nothing about *your* documents.
RAG solves this in two phases:

```
 PHASE A — INDEXING (offline, run once per new document)       command: python main.py ingest

   data/*.pdf,.md,.txt
        │
        ▼
   [1] Ingestion  ──►  [2] Chunking  ──►  [3] Embeddings  ──►  [4] Vector DB
   read files          cut into           text → vector        store vectors
                       small pieces       (list of floats)     on disk


 PHASE B — QUERYING (online, run for every question)           command: python main.py ask "..."

   "Combien de jours de télétravail ?"
        │
        ▼
   [3] Embeddings ──►  [5] Retrieval  ──►  [6] Prompt  ──►  [7] LLM  ──►  answer + sources
   question → vector    find the closest    question +       write the
                        chunks in [4]       chunks           answer
                                            └──── optional (off by default) ────┘
```

The key idea is that **two texts with similar meaning get similar vectors**. So finding the
passages relevant to a question becomes a geometry problem: find the vectors closest to the
question's vector.

By default the LLM is **off**, which means **retrieval-only mode**: you get the passages,
their source file and a similarity score. This is often enough, and it's cheaper, faster,
fully local, and can't hallucinate.

---

## 2. Project structure

```
rag-project/
├── README.md                     this file
├── requirements.txt              Python dependencies
├── .env.example                  template for secrets (copy to .env)
├── .gitignore                    files Git must ignore (.env, vector_store/, logs...)
├── config.yaml                   all settings: model, chunk size, top_k, LLM...
├── data/
│   └── conges.md                 sample document (French HR rules) — put your files here
├── src/
│   ├── ingestion/loader.py       Step 1 — read files
│   ├── chunking/chunker.py       Step 2 — split text
│   ├── embeddings/embedder.py    Step 3 — text → vectors
│   ├── vectordb/vector_store.py  Step 4 — store & search vectors
│   ├── retrieval/retriever.py    Step 5 — question → best chunks
│   ├── prompts/prompt_templates.py  Step 6 — build the LLM prompt
│   ├── llm/llm_client.py         Step 7 — call the LLM
│   ├── api/routes.py             Step 8 — HTTP API
│   └── utils/helpers.py          Step 0 — config + logging
├── tests/test_app.py             Step 10 — unit tests
├── logs/                         app.log is written here at runtime
└── main.py                       Step 9 — entry point, wires everything together
```

Each folder has an empty `__init__.py`. It marks the folder as a Python **package**, so you
can write `from src.chunking.chunker import chunk_text`.

---

## 3. Installation

### Prerequisites

| Tool | Version | Check |
|---|---|---|
| Python | 3.10 – 3.12 recommended | `python --version` (or `python3 --version`) |
| pip | any recent | `pip --version` |
| Disk space | ~2–3 GB | PyTorch + embedding model |
| Internet | first run only | to download packages and the model |

No GPU is needed. Everything runs on a normal CPU.

### 3.1 Unzip and enter the project

```bash
cd path/to/rag-project
```

### 3.2 Create a virtual environment

A virtual environment isolates this project's packages from the rest of your system.

**Linux / macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
> If PowerShell blocks the script: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then retry.

**Windows (cmd)**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

Your prompt now starts with `(.venv)`. Activate it again each time you open a new terminal.

### 3.3 Install the dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This takes a few minutes, mostly because of PyTorch, which sentence-transformers uses.

> **Optional, smaller download (CPU-only PyTorch, Linux/Windows):**
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> pip install -r requirements.txt
> ```

| Package | Used in | Why |
|---|---|---|
| `pyyaml` | utils | read `config.yaml` |
| `python-dotenv` | main | load secrets from `.env` |
| `pypdf` | ingestion | extract text from PDFs |
| `sentence-transformers` | embeddings | local embedding model |
| `chromadb` | vectordb | local vector database |
| `fastapi`, `uvicorn` | api | web API + server |
| `openai` | llm | client for any OpenAI-compatible LLM (only when LLM is on) |
| `pytest` | tests | run the tests |

### 3.4 Secrets (only if you use a hosted LLM)

```bash
cp .env.example .env        # Windows: copy .env.example .env
```
Then edit `.env` and set `LLM_API_KEY=...`. Not needed for retrieval-only mode or for Ollama.

### 3.5 Check the installation

```bash
pytest -q
```
Expected: `5 passed`. These tests don't download the model, so they run in about a second.

---

## 4. Running the project

### 4.1 Index the documents

```bash
python main.py ingest
```
The first time, this downloads the embedding model (~470 MB, cached afterwards in
`~/.cache/huggingface`). Expected log:
```
... INFO rag - Ingested 1 documents -> 3 chunks (store now holds 3)
```
A `vector_store/` folder appears. That's your database.

### 4.2 Ask a question

```bash
python main.py ask "combien de jours de télétravail ?"
```
Expected output (scores will vary slightly):
```
Sources:
  [0.62] conges.md: Le télétravail est autorisé jusqu'à 2 jours par semaine...
  [0.41] conges.md: ...
```
More examples to try:
```bash
python main.py ask "quel est le plafond pour un repas d'affaires ?"
python main.py ask "délai pour envoyer un arrêt maladie"
python main.py ask "how many days of paid leave?"     # English works too (multilingual model)
```

### 4.3 Start the API

```bash
python main.py serve
```
- Interactive docs (Swagger UI): <http://localhost:8000/docs>
- Health check: <http://localhost:8000/health>

Query it with curl:

**Linux / macOS**
```bash
curl -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "combien de jours de RTT ?"}'
```
**Windows (PowerShell)**
```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/ask `
  -ContentType "application/json" -Body '{"question": "combien de jours de RTT ?"}'
```

Stop the server with `Ctrl+C`.

### 4.4 Use your own documents

1. Drop `.pdf`, `.md` or `.txt` files into `data/` (subfolders are fine).
2. Run `python main.py ingest` again.
3. Ask questions.

To start from scratch (e.g. after changing `chunk_size` or the embedding model), delete the
database first:
```bash
rm -rf vector_store          # Windows PowerShell: Remove-Item -Recurse -Force vector_store
python main.py ingest
```

### Command summary

| Command | What it does |
|---|---|
| `pytest -q` | run the unit tests |
| `python main.py ingest` | index everything in `data/` |
| `python main.py ask "..."` | ask one question in the terminal |
| `python main.py serve` | start the API on port 8000 |
| `python main.py` | print the help |

---

## 5. The pipeline, step by step

Each step below has three parts: **what** it does (functional), **how** it does it
(technical), and **what you can change**.

### Step 0 — Configuration & utilities (`src/utils/`)

**What:** central settings and logging, used by every other step.

**How:**
- `load_config("config.yaml")` reads the YAML file into a Python `dict` with `yaml.safe_load`.
  All tunable values (model name, chunk size, top_k...) live there, not in the code.
- `get_logger()` creates a logger that writes both to the terminal and to `logs/app.log`. The
  `if not logger.handlers` guard prevents adding the same handlers twice if it's called again.
- Secrets (API keys) are **not** in `config.yaml`. They come from `.env`, loaded by
  `load_dotenv()` in `main.py`, and read with `os.getenv()`. `.env` is in `.gitignore`.

**Why it matters:** separating *config* (safe to commit) from *secrets* (never committed) is
the same principle as Kubernetes ConfigMaps vs Secrets.

---

### Step 1 — Ingestion (`src/ingestion/loader.py`)

**What:** read every document in `data/` and turn it into plain text, remembering which file
it came from.

**How:**
- `load_documents(data_dir)` walks the folder recursively with `Path(data_dir).rglob("*")`.
- It keeps only `.txt`, `.md` and `.pdf` files.
- `load_file(path)`:
  - **PDF** → `pypdf.PdfReader` extracts the text of each page, then joins the pages.
    `page.extract_text() or ""` handles pages with no text (e.g. scanned images).
  - **Text/Markdown** → read directly as UTF-8.
- Empty files are skipped.

**Input → Output**
```
data/conges.md   →   [{"text": "# Règlement intérieur ...", "source": "conges.md"}]
```

**Good to know:** scanned PDFs contain images, not text. pypdf returns nothing for them;
you'd need OCR (e.g. Tesseract). The `source` field is **metadata**: it travels with the text
all the way to the final answer so the user can check where it came from.

**What you can change:** add a loader for `.docx` (python-docx), web pages, or a database.

---

### Step 2 — Chunking (`src/chunking/chunker.py`)

**What:** cut each document into small pieces ("chunks").

**Why:** an embedding summarises a text into **one** vector. A whole 50-page document as one
vector would be a blurry average of everything; a 500-character chunk is about one topic, so
its vector is precise. Also, only a few chunks fit into an LLM prompt.

**How:**
- `chunk_text(text, chunk_size=500, overlap=50)` uses **fixed-size character windows**.
  The window moves forward by `step = chunk_size - overlap`, so consecutive chunks share 50
  characters:
  ```
  text:    abcdefghij        chunk_size=4, overlap=2, step=2
  chunk 0: abcd
  chunk 1:   cdef
  chunk 2:     efgh
  ```
  The overlap means a sentence cut at a border still appears whole in at least one chunk.
- `chunk_documents(...)` applies this to every document and gives each chunk a **stable id**:
  `"conges.md-0"`, `"conges.md-1"`... Re-ingesting the same file produces the same ids, so it
  **overwrites** instead of creating duplicates.

**Input → Output**
```
[{"text": "...", "source": "conges.md"}]
   →  [{"id": "conges.md-0", "text": "...500 chars...", "source": "conges.md"}, ...]
```

**What you can change:** `chunk_size` and `overlap` in `config.yaml`. Smaller chunks are more
precise but carry less context. Better strategies: split on paragraphs/sentences, or by
headings (`#` in Markdown).

---

### Step 3 — Embeddings (`src/embeddings/embedder.py`)

**What:** convert each piece of text into a **vector**, a list of 384 numbers that
represents its meaning.

**How:**
- `Embedder(model_name)` loads a **sentence-transformers** model locally (no API, no key).
  The default `paraphrase-multilingual-MiniLM-L12-v2` is small, fast on CPU, and supports
  French and 50+ other languages.
- `embed(texts)` calls `model.encode(texts, normalize_embeddings=True)`:
  - texts are processed in batches by a neural network (a small transformer);
  - **normalisation** scales every vector to length 1, so that cosine similarity (the angle
    between two vectors) is easy and consistent to compute.
- `.tolist()` converts the NumPy array into plain Python lists for ChromaDB.

**Input → Output**
```
["Le télétravail est autorisé..."]  →  [[0.021, -0.113, 0.087, ... 384 numbers]]
```

**Important:** the **same model** must be used for indexing (Step 3 during `ingest`) and for
questions (Step 3 again during `ask`). Vectors from two different models aren't comparable.
If you change the model, delete `vector_store/` and re-ingest.

**What you can change:** the model in `config.yaml`. Larger models (e.g.
`intfloat/multilingual-e5-base`) are more accurate but slower.

---

### Step 4 — Vector database (`src/vectordb/vector_store.py`)

**What:** store the vectors with their text and metadata, and find the nearest vectors to a
given one, fast.

**How:**
- `chromadb.PersistentClient(path="vector_store")` stores everything in a local folder
  (SQLite + index files). No server to run.
- The collection is created with `{"hnsw:space": "cosine"}`, so distances are measured with
  **cosine distance**.
- **HNSW** (Hierarchical Navigable Small World) is the index ChromaDB uses: a graph that finds
  *approximately* the nearest neighbours without comparing the question to every vector. It
  stays fast with millions of vectors.
- `add(chunks, embeddings)` uses `upsert` (insert or update by id), saving for each chunk:
  id, text, metadata (`source`) and vector.
- `query(embedding, top_k)` returns the `top_k` nearest chunks. ChromaDB returns a
  **distance** (0 = identical); the code converts it to a **similarity score** with
  `1 - distance` (1 = identical), which is easier to read.
- `count()` returns how many chunks are stored.

**Alternatives:** FAISS (a library, in memory), Qdrant, Weaviate, Milvus (servers), Pinecone
(cloud), or pgvector (a PostgreSQL extension).

---

### Step 5 — Retrieval (`src/retrieval/retriever.py`)

**What:** given a question, return the most relevant chunks. This is the "R" in RAG.

**How:**
1. The question is embedded with the **same** `Embedder` (Step 3) → one vector.
2. That vector is passed to `VectorStore.query()` (Step 4) → the `top_k` nearest chunks.

```
"combien de jours de télétravail ?"
   → [0.03, -0.09, ...]
   → [{"text": "Le télétravail est autorisé jusqu'à 2 jours...", "source": "conges.md", "score": 0.62}, ...]
```

**Design note:** `Retriever` receives its `embedder` and `store` from outside (**dependency
injection**, like constructor injection in Spring). That's why the tests can replace them
with fakes and run without a model or database.

**What you can change:** `top_k` in `config.yaml`. Common improvements: **hybrid search**
(add keyword search such as BM25 for exact words, codes and typos), a **reranker** (a second
model that re-orders the results more accurately), and a **minimum score** to drop weak results.

---

### Step 6 — Prompt building (`src/prompts/prompt_templates.py`)

**What:** combine the question and the retrieved chunks into the text sent to the LLM. Only
used when the LLM is on.

**How:**
- `RAG_PROMPT` is a template with two placeholders, `{context}` and `{question}`. It tells the
  model to:
  - answer **only** from the context (limits hallucinations);
  - say "Je ne sais pas" if the answer isn't there;
  - cite the source in brackets.
- `build_prompt(question, chunks)` formats each chunk as `[source] text`, joins them, and
  fills the template with `str.format()`.

**Result sent to the LLM**
```
Tu es un assistant qui répond uniquement à partir du contexte fourni.
...
Contexte :
[conges.md] Le télétravail est autorisé jusqu'à 2 jours par semaine...

Question : combien de jours de télétravail ?
Réponse :
```

**What you can change:** the instructions, the language, the answer format (bullet points,
JSON...). Keeping prompts in their own file means you can edit them without touching logic.

---

### Step 7 — LLM generation (`src/llm/llm_client.py`)

**What:** send the prompt to a language model and get the written answer. This is the "G" in
RAG. **Off by default.**

**How:**
- Uses the `openai` Python client, but with a configurable `base_url`. Many providers expose
  the same **OpenAI-compatible API** (`/v1/chat/completions`), so one client works with
  Ollama (local), Mistral, OpenAI, vLLM, LM Studio...
- The API key comes from the `LLM_API_KEY` environment variable (`.env`). For Ollama, which
  needs no key, a placeholder `"not-needed"` is used because the client requires a value.
- `generate(prompt)` sends one user message with `temperature=0`, which makes the answer as
  deterministic and factual as possible, and returns the text of the reply.
- `main.py` only imports this module when `llm.enabled: true`, so the `openai` package isn't
  even loaded in retrieval-only mode.

---

### Step 8 — API (`src/api/routes.py`)

**What:** make the pipeline available over HTTP, so a web UI or another service can use it.

**How:**
- **FastAPI** builds the web app; **uvicorn** is the server that runs it.
- `Question` is a **Pydantic** model: FastAPI uses it to validate the JSON body
  (`{"question": "..."}`) and to generate the Swagger docs at `/docs` automatically.
- `create_app(ask_fn)` is a **factory**: it receives the `ask` function from `main.py`. The
  API layer knows nothing about embeddings or databases; it just calls `ask_fn(question)`.
- Endpoints:

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | — | `{"status": "ok"}` |
| POST | `/ask` | `{"question": "..."}` | `{"question", "answer", "sources": [{text, source, score}]}` |

`answer` is `null` in retrieval-only mode.

---

### Step 9 — Orchestration (`main.py`)

**What:** the entry point. It connects all the steps and exposes three commands.

**How:**
- At startup: `load_dotenv()` loads `.env`, `load_config()` reads `config.yaml`,
  `get_logger()` sets up logging.
- `build_components()` creates the `Embedder` and the `VectorStore`.
- **`ingest()`** = Phase A: `load_documents` → `chunk_documents` → `embedder.embed` →
  `store.add`, then logs the counts.
- **`make_ask()`** = Phase B setup: builds the `Retriever` (and the `LLMClient` if enabled)
  **once**, then returns an `ask(question)` function. The returned function is a **closure**:
  it remembers `retriever` and `llm`, so the model isn't reloaded on every question.
  `ask()` retrieves chunks, optionally builds the prompt and calls the LLM, and returns a dict.
- **`main()`** reads `sys.argv` to pick the command: `ingest`, `ask "..."`, or `serve`.
  `serve` passes `make_ask()` to `create_app()` and starts uvicorn on `127.0.0.1:8000`.

**Full flow of one question**
```
main.py ask "..."
  └─ make_ask()                 load model + DB once
       └─ ask(question)
            ├─ Retriever.retrieve()
            │    ├─ Embedder.embed([question])      Step 3
            │    └─ VectorStore.query(vector, k)    Step 4
            ├─ build_prompt(question, chunks)       Step 6   (if LLM on)
            └─ LLMClient.generate(prompt)           Step 7   (if LLM on)
  └─ print answer + sources
```

---

### Step 10 — Tests (`tests/test_app.py`)

**What:** check that each piece works, quickly and without downloading anything.

**How:** `pytest` finds every function starting with `test_` and runs it.

| Test | Checks |
|---|---|
| `test_chunk_text_overlap` | consecutive chunks share the overlap |
| `test_chunk_documents_ids` | ids are stable: `a.txt-0`, `a.txt-1`... |
| `test_loader_reads_text_files` | supported files are read, others ignored (uses pytest's `tmp_path`) |
| `test_prompt_contains_question_and_source` | the prompt includes the question and `[source]` |
| `test_retriever_with_fakes` | the retriever works with a fake embedder and store (no model, no DB) |

Run them with `pytest -q`, or `pytest -v` to see each test name.

---

## 6. Turning on the LLM

1. In `config.yaml`, set `llm.enabled: true`.
2. Choose one option:

**Option A — Local with Ollama (free, private, no key)**
```bash
# install Ollama from https://ollama.com, then:
ollama pull mistral
ollama serve                 # often already running in the background after install
```
Keep `base_url: http://localhost:11434/v1` and `model: mistral`.

**Option B — Hosted API (Mistral, OpenAI...)**
```yaml
llm:
  enabled: true
  base_url: https://api.mistral.ai/v1
  model: mistral-small-latest
```
and in `.env`: `LLM_API_KEY=your_key`.

3. Ask again: `python main.py ask "combien de jours de RTT ?"` now prints an `Answer:`
   followed by the sources.

---

## 7. Configuration reference

| Key | Default | Effect | Re-ingest needed? |
|---|---|---|---|
| `data_dir` | `data` | folder scanned for documents | yes |
| `chunking.chunk_size` | `500` | characters per chunk | yes (delete `vector_store/`) |
| `chunking.overlap` | `50` | characters shared by neighbours | yes (delete `vector_store/`) |
| `embeddings.model` | multilingual MiniLM | embedding model | yes (delete `vector_store/`) |
| `vectordb.path` | `vector_store` | database folder | — |
| `vectordb.collection` | `docs` | collection name | — |
| `retrieval.top_k` | `3` | number of chunks returned | no |
| `llm.enabled` | `false` | retrieval-only vs RAG with generation | no |
| `llm.base_url` | Ollama URL | OpenAI-compatible endpoint | no |
| `llm.model` | `mistral` | model name on that endpoint | no |

---

## 8. Troubleshooting

| Problem | Cause / fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project root (the folder containing `main.py`). |
| `ModuleNotFoundError: yaml / chromadb / ...` | The virtual environment isn't active, or install failed: activate `.venv` and re-run `pip install -r requirements.txt`. |
| `ask` returns no sources | You haven't run `python main.py ingest` yet, or `data/` is empty. |
| Results are poor after changing chunking/model | Old vectors are still stored: delete `vector_store/` and re-ingest. |
| A PDF gives no results | It's probably scanned (images): pypdf can't read it without OCR. |
| First `ingest` is slow | It's downloading the model (~470 MB) once; later runs are fast. |
| `Connection refused` with the LLM on | Ollama isn't running (`ollama serve`) or `base_url` is wrong. |
| `401 Unauthorized` with the LLM on | `LLM_API_KEY` missing or wrong in `.env`. |
| Port 8000 already in use | Stop the other process, or change `port=8000` in `main.py`. |

---

## 9. Limits of this version and next steps

This project is deliberately minimal for learning. Next improvements, roughly in order of impact:

1. **Hybrid search**: add BM25 keyword search next to vector search, for exact values,
   codes, names and typos.
2. **Smarter chunking**: split by paragraphs or headings; keep page numbers in metadata.
3. **Reranking**: re-order the top 20 results with a cross-encoder, then keep the top 3.
4. **Evaluation**: a file of test questions with expected sources, plus a script that measures
   hit rate. Without it, you can't tell whether a change helped.
5. **Incremental ingestion**: only re-index changed files, and remove deleted ones.
6. **Packaging**: `pyproject.toml`, Docker image, and a proper logging/observability setup.
