import json
import faiss
import numpy as np
import pickle
import os
from sentence_transformers import SentenceTransformer

# ── Configuration ──────────────────────────────────────────────
CHUNKS_FILE   = "embeddings/chunks.json"
INDEX_FILE    = "embeddings/faiss.index"
MAPPING_FILE  = "embeddings/mapping.pkl"
MODEL_NAME    = "all-MiniLM-L6-v2"  # lightweight, offline after first download
BATCH_SIZE    = 256

def build_index():
    # Load chunks
    print("📂 Loading chunks...")
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"   {len(chunks)} chunks loaded")

    # Load embedding model
    print("\n🤖 Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    # Extract texts
    texts = [chunk["text"] for chunk in chunks]

    # Generate embeddings in batches
    print("\n⚙️  Generating embeddings (this may take a few minutes)...")
    all_embeddings = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        embeddings = model.encode(batch, show_progress_bar=False)
        all_embeddings.append(embeddings)

        # Progress update
        processed = min(i + BATCH_SIZE, len(texts))
        percent = (processed / len(texts)) * 100
        print(f"   {processed}/{len(texts)} chunks embedded ({percent:.1f}%)")

    # Stack all embeddings
    all_embeddings = np.vstack(all_embeddings).astype("float32")

    # Build FAISS index
    print("\n🗂️  Building FAISS index...")
    dimension = all_embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(all_embeddings)

    # Save index
    os.makedirs("embeddings", exist_ok=True)
    faiss.write_index(index, INDEX_FILE)

    # Save chunk mapping (so we can retrieve original text)
    with open(MAPPING_FILE, "wb") as f:
        pickle.dump(chunks, f)

    print(f"\n✅ Index built successfully!")
    print(f"   Total vectors: {index.ntotal}")
    print(f"   Saved index to: {INDEX_FILE}")
    print(f"   Saved mapping to: {MAPPING_FILE}")

if __name__ == "__main__":
    build_index()