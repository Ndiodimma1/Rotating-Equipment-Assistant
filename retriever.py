import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

# ── Configuration ──────────────────────────────────────────────
INDEX_FILE   = "embeddings/faiss.index"
MAPPING_FILE = "embeddings/mapping.pkl"
MODEL_NAME   = "all-MiniLM-L6-v2"
TOP_K        = 5  # number of chunks to retrieve per query

class Retriever:
    def __init__(self):
        print("🔍 Loading retriever...")
        self.model = SentenceTransformer(MODEL_NAME)
        self.index = faiss.read_index(INDEX_FILE)
        with open(MAPPING_FILE, "rb") as f:
            self.chunks = pickle.load(f)
        print("✅ Retriever ready")

    def retrieve(self, query: str, top_k: int = TOP_K) -> list:
        """Find the most relevant chunks for a given query."""
        # Embed the query
        query_vector = self.model.encode([query]).astype("float32")

        # Search FAISS index
        distances, indices = self.index.search(query_vector, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.chunks[idx]
            results.append({
                "text": chunk["text"],
                "source": chunk["source"],
                "distance": float(dist)
            })

        return results

    def format_context(self, results: list) -> tuple:
        """Format retrieved chunks into a context string for the LLM."""
        if not results:
            return "", []

        context_parts = []
        sources = []

        for i, result in enumerate(results):
            context_parts.append(
                f"[Excerpt {i+1} from {result['source']}]\n{result['text']}"
            )
            if result["source"] not in sources:
                sources.append(result["source"])

        context = "\n\n".join(context_parts)
        return context, sources


# ── Quick test ─────────────────────────────────────────────────
if __name__ == "__main__":
    retriever = Retriever()

    test_query = "What are the types of mechanical seals?"
    print(f"\n🔎 Test query: '{test_query}'")
    print("-" * 50)

    results = retriever.retrieve(test_query)
    context, sources = retriever.format_context(results)

    print(f"📚 Sources found: {sources}")
    print(f"\n📄 Retrieved context preview:")
    print(context[:500] + "...")