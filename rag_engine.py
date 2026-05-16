import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama
from prompts import select_prompt

EMBED_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "codellama"  # fallback: "llama3", "mistral"
TOP_K = 5


class RAGEngine:
    def __init__(self):
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.index = None
        self.chunks = []
        self.dim = 384  # all-MiniLM-L6-v2 output dim

    def build_index(self, chunks: list[dict]) -> int:
        """Embed chunks and build FAISS index. Returns number of chunks indexed."""
        if not chunks:
            return 0

        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.encode(texts, show_progress_bar=False, batch_size=32)
        embeddings = np.array(embeddings, dtype="float32")

        self.index = faiss.IndexFlatL2(self.dim)
        self.index.add(embeddings)
        return len(chunks)

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[dict]:
        """Retrieve top-k most relevant chunks for a query."""
        if self.index is None or self.index.ntotal == 0:
            return []

        query_vec = self.embedder.encode([query], show_progress_bar=False)
        query_vec = np.array(query_vec, dtype="float32")

        k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(query_vec, k)

        results = []
        for idx in indices[0]:
            if idx != -1:
                results.append(self.chunks[idx])
        return results

    def build_context(self, chunks: list[dict]) -> str:
        """Format retrieved chunks into a single context string."""
        parts = []
        for c in chunks:
            meta = c["metadata"]
            header = f"# File: {meta['filename']} | Lines {meta['start_line']}-{meta['end_line']}"
            parts.append(f"{header}\n{c['text']}")
        return "\n\n---\n\n".join(parts)

    def query(self, question: str) -> str:
        """Full RAG pipeline: retrieve → build context → generate answer."""
        if self.index is None or self.index.ntotal == 0:
            return "No code loaded. Please upload source files first."

        relevant_chunks = self.retrieve(question)
        if not relevant_chunks:
            return "No relevant code sections found for your question."

        context = self.build_context(relevant_chunks)
        prompt_template = select_prompt(question)
        prompt = prompt_template.format(context=context, question=question)

        try:
            response = ollama.chat(
                model=OLLAMA_MODEL,
                messages=[{"role": "user", "content": prompt}],
            )
            return response["message"]["content"]
        except Exception as e:
            return f"LLM error: {str(e)}\n\nMake sure Ollama is running and '{OLLAMA_MODEL}' is pulled.\nRun: ollama pull {OLLAMA_MODEL}"

    def reset(self):
        """Clear the index and stored chunks."""
        self.index = None
        self.chunks = []
