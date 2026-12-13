"""Step 2 - Chunking: split long texts into small overlapping pieces."""


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Fixed-size character windows. The overlap keeps sentences cut at a border
    present in both neighbouring chunks."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    step = chunk_size - overlap
    return [text[i:i + chunk_size] for i in range(0, len(text), step) if text[i:i + chunk_size].strip()]


def chunk_documents(docs: list[dict], chunk_size: int, overlap: int) -> list[dict]:
    """Return [{"id", "text", "source"}] - the id is stable, so re-ingesting overwrites."""
    chunks = []
    for doc in docs:
        for i, piece in enumerate(chunk_text(doc["text"], chunk_size, overlap)):
            chunks.append({"id": f"{doc['source']}-{i}", "text": piece, "source": doc["source"]})
    return chunks
