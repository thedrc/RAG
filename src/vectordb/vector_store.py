"""Step 4 - Vector DB: store vectors and find the nearest ones (ChromaDB, local)."""
import chromadb


class VectorStore:
    def __init__(self, path: str, collection: str):
        client = chromadb.PersistentClient(path=path)
        self.collection = client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})

    def add(self, chunks: list[dict], embeddings: list[list[float]]) -> None:
        self.collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[{"source": c["source"]} for c in chunks],
            embeddings=embeddings,
        )

    def query(self, embedding: list[float], top_k: int) -> list[dict]:
        res = self.collection.query(query_embeddings=[embedding], n_results=top_k)
        return [
            {"text": doc, "source": meta["source"], "score": round(1 - dist, 3)}  # cosine distance -> similarity
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def count(self) -> int:
        return self.collection.count()
