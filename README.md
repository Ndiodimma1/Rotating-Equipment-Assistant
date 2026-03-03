# Rotating-Equipment-Assistant (RotaBot)

An AI-powered field assistant chatbot for rotating equipment engineers, built to provide instant, document-grounded answers on pumps, compressors, and turbines — without needing to flip through manuals on the job.

---

## Motivation

As an engineer trainee at a petroleum refinery, one of the biggest challenges on the job is getting quick answers to technical questions when a senior engineer is not available. You might be working on a pump and need to quickly check what a pressure reading on a seal plan meter means, or want to confirm what cavitation sounds like, or need to recall the steps for a mechanical seal replacement.

SOPs, OEM manuals, and engineering handbooks exist — but searching through them under time pressure is inefficient. RotaBot solves this by letting engineers ask natural language questions and getting instant, accurate answers drawn directly from their own technical documents.

---

## What RotaBot Can Answer

- Types of mechanical seals, impellers, and bearings
- Seal plan configurations and pressure readings
- Causes and symptoms of cavitation
- Compressor surge, choke, and operating envelope questions
- Turbine blade types, cooling systems, and seal types
- Maintenance and inspection procedures
- Equipment troubleshooting guidance

If a question falls outside the uploaded documents, RotaBot responds by directing the engineer to consult their supervisor — no hallucinated answers.

---

## Tech Stack & Architecture

```
User Question
      │
      ▼
[Streamlit UI]  ──────────────────────────────────────────┐
      │                                                    │
      ▼                                                    │
[Query Embedder]                                           │
sentence-transformers (all-MiniLM-L6-v2)                  │
      │                                                    │
      ▼                                                    │
[FAISS Vector Search] ◄── embeddings/faiss.index          │
      │                    (local, offline)                │
      ▼                                                    │
[Top-K Relevant Chunks]                                    │
      │                                                    │
      ▼                                                    │
[Groq LLM API]                                            │
llama-3.3-70b-versatile                                   │
      │                                                    │
      ▼                                                    │
[Answer + Sources] ───────────────────────────────────────┘
      │
      ▼
[Chat Log Saved to chat_logs/YYYY-MM-DD.json]
```

| Component        | Tool                              |
|------------------|-----------------------------------|
| UI               | Streamlit                         |
| PDF Parsing      | PyMuPDF (fitz)                    |
| Embeddings       | sentence-transformers (local)     |
| Vector Store     | FAISS (local)                     |
| LLM              | Groq API (llama-3.3-70b-versatile)|
| Language         | Python 3.13                       |

The RAG pipeline (PDF parsing, chunking, embeddings, and vector search) runs entirely locally on the machine. Only the final answer generation step uses the Groq API.

---

## Project Structure

```
Rotating-Equipment-Assistant/
├── data/                   # PDF knowledge base (OEM manuals, SOPs)
├── embeddings/
│   ├── chunks.json         # Extracted text chunks (39,705 chunks)
│   ├── faiss.index         # FAISS vector index
│   └── mapping.pkl         # Chunk-to-source mapping
├── chat_logs/              # Auto-saved conversation logs (JSON)
├── Screenshots/            # App screenshots
├── ingest.py               # PDF ingestion and chunking pipeline
├── embed.py                # Embedding generation and FAISS index builder
├── retriever.py            # FAISS semantic search engine
├── llm.py                  # Groq LLM answer generation engine
├── app.py                  # Streamlit chat UI
├── .env                    # API key (not committed to GitHub)
└── README.md
```

---

## Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/Rotating-Equipment-Assistant.git
cd Rotating-Equipment-Assistant
```

### 2. Create and activate virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install streamlit groq PyMuPDF sentence-transformers faiss-cpu python-dotenv langchain langchain-community
```

### 4. Set up your Groq API key
Create a `.env` file in the root folder:
```
GROQ_API_KEY=your_groq_api_key_here
```
Get a free API key at [console.groq.com](https://console.groq.com)

### 5. Add your PDF documents
Copy your technical PDFs (OEM manuals, SOPs, engineering handbooks) into the `data/` folder.

### 6. Run the ingestion and embedding pipeline
```bash
python ingest.py
python embed.py
```

### 7. Launch the app
```bash
streamlit run app.py
```

---

## Adding New Documents

To add new PDFs to the knowledge base:
1. Copy the new PDF files into the `data/` folder
2. Rerun the ingestion pipeline:
```bash
python ingest.py
python embed.py
```
3. Restart the app — the new documents are now searchable

---

## Features

- **Document-grounded answers** — responses are strictly based on uploaded PDFs, no hallucination
- **Equipment filter** — switch context between Pumps, Compressors, Turbines, or All Equipment
- **Source citations** — every answer shows which PDF it came from
- **Chat history** — all conversations are auto-saved to daily JSON log files
- **Log viewer** — browse and reload past sessions from the sidebar
- **Supervisor redirect** — if a question is outside the documents, RotaBot directs the engineer to their supervisor

---

## Future Improvements

- [ ] **Voice input** — allow engineers to ask questions hands-free on the field
- [ ] **Scanned PDF support** — add OCR pipeline for image-based PDFs
- [ ] **Mobile-friendly UI** — responsive design for use on phones and tablets
- [ ] **Multi-language support** — answer questions in local languages
- [ ] **Equipment-specific vector indexes** — separate FAISS indexes per equipment type for more precise retrieval
- [ ] **Offline LLM** — integrate a quantized local model (e.g. Qwen2.5:3b via Ollama) for fully air-gapped deployment
- [ ] **Admin dashboard** — track most asked questions, knowledge gaps, and usage analytics
- [ ] **Image support** — attach equipment photos and get visual diagnosis assistance

---

## Important Notes

- Never commit your `.env` file to GitHub — add it to `.gitignore`
- The `data/` folder contains proprietary OEM documents — consider adding it to `.gitignore` as well
- The `embeddings/` folder can be regenerated anytime by rerunning `ingest.py` and `embed.py`

---

## Author

**Thaddeaus Ndiodimma** — Mechanical & Machine Learning Engineer  
Experienced in rotating equipment, predictive maintenance, and oil & gas operations.  
[GitHub](https://github.com/YOUR_USERNAME) · [LinkedIn](https://linkedin.com/in/YOUR_PROFILE)
