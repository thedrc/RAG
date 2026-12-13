"""Step 3 - Embeddings: turn text into vectors (lists of floats)."""
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)  # runs locally, no API key

    def embed(self, texts: list[str]) -> list[list[float]]:
        # normalize -> cosine similarity == dot product
        return self.model.encode(texts, normalize_embeddings=True).tolist()
