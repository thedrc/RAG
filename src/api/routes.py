"""Step 8 - API: expose the pipeline over HTTP (FastAPI). Docs at http://localhost:8000/docs"""
from fastapi import FastAPI
from pydantic import BaseModel


class Question(BaseModel):
    question: str


def create_app(ask_fn) -> FastAPI:
    """ask_fn(question) -> dict. Injected from main.py, so the API knows nothing about RAG internals."""
    app = FastAPI(title="RAG API")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/ask")
    def ask(q: Question):
        return ask_fn(q.question)

    return app
