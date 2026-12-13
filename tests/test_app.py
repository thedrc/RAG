"""Fast tests: no model download, no DB. Run with:  pytest -q"""
from src.chunking.chunker import chunk_documents, chunk_text
from src.ingestion.loader import load_documents
from src.prompts.prompt_templates import build_prompt
from src.retrieval.retriever import Retriever


def test_chunk_text_overlap():
    chunks = chunk_text("abcdefghij", chunk_size=4, overlap=2)
    assert chunks[0] == "abcd"
    assert chunks[1] == "cdef"  # last 2 chars of chunk 0 are repeated


def test_chunk_documents_ids():
    chunks = chunk_documents([{"text": "x" * 25, "source": "a.txt"}], chunk_size=10, overlap=0)
    assert [c["id"] for c in chunks] == ["a.txt-0", "a.txt-1", "a.txt-2"]


def test_loader_reads_text_files(tmp_path):
    (tmp_path / "note.md").write_text("Bonjour", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"ignored")
    docs = load_documents(str(tmp_path))
    assert docs == [{"text": "Bonjour", "source": "note.md"}]


def test_prompt_contains_question_and_source():
    prompt = build_prompt("Quel délai ?", [{"text": "30 jours", "source": "guide.pdf"}])
    assert "Quel délai ?" in prompt and "[guide.pdf] 30 jours" in prompt


def test_retriever_with_fakes():
    class FakeEmbedder:
        def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]

    class FakeStore:
        def query(self, embedding, top_k):
            return [{"text": "hit", "source": "s", "score": 1.0}] * top_k

    assert len(Retriever(FakeEmbedder(), FakeStore(), top_k=2).retrieve("q")) == 2
