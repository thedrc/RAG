"""Step 1 - Ingestion: read files from disk and return plain text + metadata."""
from pathlib import Path

from pypdf import PdfReader


def load_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8")


def load_documents(data_dir: str) -> list[dict]:
    """Return [{"text": ..., "source": "file name"}] for every supported file."""
    docs = []
    for path in sorted(Path(data_dir).rglob("*")):
        if path.suffix.lower() in {".txt", ".md", ".pdf"}:
            text = load_file(path).strip()
            if text:
                docs.append({"text": text, "source": path.name})
    return docs
