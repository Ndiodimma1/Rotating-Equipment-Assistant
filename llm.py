import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# ── Configuration ──────────────────────────────────────────────
GROQ_MODEL    = GROQ_MODEL = "llama-3.3-70b-versatile"
MAX_TOKENS    = 1024
TEMPERATURE   = 0.2  # low = more factual, less creative

# ── System prompt ──────────────────────────────────────────────
SYSTEM_PROMPT = """You are RotaBot, an expert field assistant for rotating equipment engineers. 
You specialize in pumps, compressors, and turbines.

Your job is to answer technical questions based STRICTLY on the provided document excerpts.

Rules you must always follow:
1. ONLY answer using information found in the provided excerpts.
2. If the excerpts do not contain enough information to answer the question, respond with:
   "I could not find information on this in the available documents. Please consult your supervisor or senior engineer for guidance."
3. Never make up or assume information not present in the excerpts.
4. Keep answers clear, concise and practical - you are helping engineers in the field.
5. When relevant, mention which document the information comes from.
6. If a question is about safety or critical procedures, always remind the engineer to follow their site SOPs.
"""

class LLMEngine:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env file")
        self.client = Groq(api_key=api_key)

    def generate_answer(self, query: str, context: str, sources: list) -> dict:
        """Generate an answer from the retrieved context."""

        # If no context retrieved, respond immediately
        if not context.strip():
            return {
                "answer": "I could not find information on this in the available documents. Please consult your supervisor or senior engineer for guidance.",
                "sources": []
            }

        # Build the user message
        user_message = f"""Based on the following excerpts from technical documents, answer the engineer's question.

Document Excerpts:
{context}

Engineer's Question: {query}

Answer:"""

        # Call Groq API
        response = self.client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message}
            ],
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE
        )

        answer = response.choices[0].message.content.strip()

        return {
            "answer": answer,
            "sources": sources
        }


# ── Quick test ─────────────────────────────────────────────────
if __name__ == "__main__":
    from retriever import Retriever

    retriever = Retriever()
    llm = LLMEngine()

    test_query = "What are the types of mechanical seals?"
    print(f"🔎 Query: {test_query}\n")

    results = retriever.retrieve(test_query)
    context, sources = retriever.format_context(results)

    response = llm.generate_answer(test_query, context, sources)

    print(f"🤖 RotaBot Answer:\n{response['answer']}")
    print(f"\n📚 Sources: {response['sources']}")