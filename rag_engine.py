import re
import fitz  # PyMuPDF
import numpy as np
import faiss
import requests
import json
from sentence_transformers import SentenceTransformer # embedding models
from typing import List, Dict

# Config 
EMBED_MODEL_NAME = "all-MiniLM-L6-v2" 
OLLAMA_URL       = "http://localhost:11434"
OLLAMA_MODEL     = "llama3.2:3b"   

_embed_model = None

def get_embed_model():
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME) # coverts text to embeddings
    return _embed_model

# Check Ollama status
def check_ollama() -> dict:
    """Returns {running: bool, model_ready: bool, error: str}"""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        if r.status_code != 200:
            return {"running": False, "model_ready": False, "error": "Ollama not responding"}
        models = [m["name"] for m in r.json().get("models", [])]
        model_ready = any(OLLAMA_MODEL.split(":")[0] in m for m in models)
        return {"running": True, "model_ready": model_ready, "models": models, "error": ""}
    except Exception as e:
        return {"running": False, "model_ready": False, "error": str(e)}

# PDF Text Extraction
def extract_text_from_pdf(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    texts = [page.get_text() for page in doc]
    doc.close()
    return "\n".join(texts)

def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> List[str]:
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0, max(1, len(words) - overlap), step):
        chunk = " ".join(words[i : i + chunk_size])
        if len(chunk.strip()) > 60:
            chunks.append(chunk.strip())
    return chunks

# Vector Store
class VectorStore:
    def __init__(self):
        self.index    = None
        self.chunks:  List[str]  = []
        self.metadata: List[Dict] = []

    def add_document(self, doc_name: str, pdf_path: str) -> int:
        text   = extract_text_from_pdf(pdf_path)
        chunks = chunk_text(text)
        model  = get_embed_model()
        embs   = model.encode(chunks, show_progress_bar=False, batch_size=32)
        embs   = np.array(embs, dtype="float32")
        faiss.normalize_L2(embs)

        if self.index is None:
            self.index = faiss.IndexFlatIP(embs.shape[1])

        self.index.add(embs)
        for chunk in chunks:
            self.chunks.append(chunk)
            self.metadata.append({"doc": doc_name})

        return len(chunks)

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        if self.index is None or self.index.ntotal == 0:
            return []
        model = get_embed_model()
        q_emb = np.array(model.encode([query], show_progress_bar=False), dtype="float32")
        faiss.normalize_L2(q_emb)
        scores, indices = self.index.search(q_emb, min(top_k, self.index.ntotal))
        return [
            {"chunk": self.chunks[i], "doc": self.metadata[i]["doc"], "score": float(s)}
            for s, i in zip(scores[0], indices[0]) if i >= 0
        ]

    def list_docs(self) -> List[str]:
        seen = []
        for m in self.metadata:
            if m["doc"] not in seen:
                seen.append(m["doc"])
        return seen

# Ollama LLM Answer
def generate_answer(query: str, contexts: List[Dict]) -> Dict:
    if not contexts:
        return {"answer": "I couldn't find relevant information in the uploaded documents.", "sources": []}

    # Build context block
    context_text = ""
    sources_used = []
    for ctx in contexts:
        if ctx["doc"] not in sources_used:
            sources_used.append(ctx["doc"])
        #context_text += f"\n[Source: {ctx['doc']}]\n{ctx['chunk']}\n"
        # Limit each chunk to 200 words to reduce tokens
        chunk_preview = " ".join(ctx['chunk'].split()[:200])
        context_text += f"\n[Source: {ctx['doc']}]\n{chunk_preview}\n"

    prompt = f"""You are a helpful assistant. Answer the question using ONLY the context provided below.
If the answer is not in the context, say "I couldn't find this information in the provided documents."
Be accurate, concise, and cite which document the information came from.

Context:
{context_text.strip()}

Question: {query}

Answer:"""

    # Call Ollama
    status = check_ollama()
    if not status["running"]:
        return {
            "answer": "Ollama is not running. Please start it with: `ollama serve`",
            "sources": sources_used,
            "ollama_error": True
        }
    if not status["model_ready"]:
        return {
            "answer": f"Model not found. Please run: `ollama pull {OLLAMA_MODEL}`",
            "sources": sources_used,
            "ollama_error": True
        }

    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout = 300 #120
        )
        answer = r.json().get("response", "No response from model.").strip()
    except Exception as e:
        answer = f"LLM error: {str(e)}"

    return {
        "answer": answer,
        "sources": sources_used,
        "context_snippets": [c["chunk"][:300] for c in contexts[:3]],
    }

# Singleton
_store = VectorStore()

def get_store() -> VectorStore:
    return _store
