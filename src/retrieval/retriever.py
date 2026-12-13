"""Step 5 - Retrieval: question -> vector -> most similar chunks."""


class Retriever:
    def __init__(self, embedder, store, top_k: int = 3):
        self.embedder = embedder
        self.store = store
        self.top_k = top_k

    def retrieve(self, question: str) -> list[dict]:
        query_vector = self.embedder.embed([question])[0]
        return self.store.query(query_vector, self.top_k)
