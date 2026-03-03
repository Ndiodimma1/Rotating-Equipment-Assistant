import os
import json
import fitz  # PyMuPDF
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────
DATA_DIR        = "data"          # put your PDFs here
CHUNKS_FILE     = "embeddings/chunks.json"
CHUNK_SIZE      = 500             # characters per chunk
CHUNK_OVERLAP   = 100             # overlap between chunks


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF file."""
    doc = fitz.open(pdf_path)
    full_text = ""
    for page_num, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            full_text += f"\n[Page {page_num + 1}]\n{text}"
    doc.close()
    return full_text


def split_into_chunks(text: str, source: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list:
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    chunk_id = 0

    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end]

        if chunk_text.strip():
            chunks.append({
                "id": f"{source}_chunk_{chunk_id}",
                "source": source,
                "text": chunk_text
            })
            chunk_id += 1

        start += chunk_size - overlap  # move forward with overlap

    return chunks


def ingest_pdfs():
    """Main ingestion function - processes all PDFs in data/ folder."""
    pdf_files = list(Path(DATA_DIR).glob("*.pdf"))

    if not pdf_files:
        print("❌ No PDF files found in the data/ folder.")
        print("   Please add your pump, compressor, and turbine PDFs to the data/ folder.")
        return

    all_chunks = []

    for pdf_path in pdf_files:
        print(f"📄 Processing: {pdf_path.name}")
        text = extract_text_from_pdf(str(pdf_path))

        if not text.strip():
            print(f"   ⚠️  No text extracted from {pdf_path.name} - may be a scanned PDF")
            continue

        chunks = split_into_chunks(text, source=pdf_path.name)
        all_chunks.extend(chunks)
        print(f"   ✅ {len(chunks)} chunks extracted")

    # Save chunks to JSON
    os.makedirs("embeddings", exist_ok=True)
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Ingestion complete!")
    print(f"   Total chunks: {len(all_chunks)}")
    print(f"   Saved to: {CHUNKS_FILE}")


if __name__ == "__main__":
    ingest_pdfs()