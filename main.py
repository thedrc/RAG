"""Entry point.

    python main.py ingest                 # load data/ -> chunk -> embed -> store
    python main.py ask "votre question"   # retrieve (+ generate if llm.enabled)
    python main.py serve                  # start the API on http://localhost:8000
"""
import sys

from dotenv import load_dotenv

from src.chunking.chunker import chunk_documents
from src.embeddings.embedder import Embedder
from src.ingestion.loader import load_documents
from src.prompts.prompt_templates import build_prompt
from src.retrieval.retriever import Retriever
from src.utils.helpers import get_logger, load_config
from src.vectordb.vector_store import VectorStore

load_dotenv()
cfg = load_config()
log = get_logger()


def build_components():
    embedder = Embedder(cfg["embeddings"]["model"])
    store = VectorStore(cfg["vectordb"]["path"], cfg["vectordb"]["collection"])
    return embedder, store


def ingest():
    embedder, store = build_components()
    docs = load_documents(cfg["data_dir"])
    chunks = chunk_documents(docs, cfg["chunking"]["chunk_size"], cfg["chunking"]["overlap"])
    store.add(chunks, embedder.embed([c["text"] for c in chunks]))
    log.info("Ingested %d documents -> %d chunks (store now holds %d)", len(docs), len(chunks), store.count())


def make_ask():
    embedder, store = build_components()
    retriever = Retriever(embedder, store, cfg["retrieval"]["top_k"])
    llm = None
    if cfg["llm"]["enabled"]:
        from src.llm.llm_client import LLMClient  # imported only when needed
        llm = LLMClient(cfg["llm"]["base_url"], cfg["llm"]["model"])

    def ask(question: str) -> dict:
        chunks = retriever.retrieve(question)
        log.info("Question: %r -> %d chunks", question, len(chunks))
        answer = llm.generate(build_prompt(question, chunks)) if llm else None
        return {"question": question, "answer": answer, "sources": chunks}

    return ask


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "ingest":
        ingest()
    elif command == "ask" and len(sys.argv) > 2:
        result = make_ask()(" ".join(sys.argv[2:]))
        if result["answer"]:
            print(f"\nAnswer:\n{result['answer']}\n")
        print("Sources:")
        for c in result["sources"]:
            print(f"  [{c['score']}] {c['source']}: {c['text'][:150].strip()}...")
    elif command == "serve":
        import uvicorn
        from src.api.routes import create_app
        uvicorn.run(create_app(make_ask()), host="127.0.0.1", port=8000)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
