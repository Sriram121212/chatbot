# DocMind v2 – Accurate Local Document Chatbot

Powered by **Ollama + Llama 3.2 (3B)** — fully local, no internet, no paid APIs.

## One-Time Setup

### Step 1 — Install Ollama
Download from https://ollama.com/download and install it.

### Step 2 — Pull the LLM model (run once, ~2GB download)
```bash
ollama pull llama3.2:3b
```

### Step 3 — Install Python dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Start the chatbot server
```bash
cd doc_chatbot
python server.py
```

### Step 5 — Open browser
Go to **http://localhost:8000**

---

## How It Works

```
Your PDFs
  → PyMuPDF extracts all text
  → Split into 400-word chunks (80-word overlap)
  → sentence-transformers embeds each chunk (local, ~90MB)
  → FAISS vector index stores embeddings

User Question
  → Embed question → FAISS cosine search → top 5 relevant chunks
  → Chunks sent as context to Llama 3.2 via Ollama
  → Llama reads context + question → generates accurate answer
  → Answer shown with source document names
```

## Why This Is Accurate

| Old (v1) | New (v2) |
|---|---|
| Extracts sentences by keyword match | Llama 3.2 reads and reasons |
| Can't paraphrase or explain | Generates natural language answers |
| Misses implicit answers | Understands context deeply |
| No reasoning | Full LLM reasoning |

## Sample Questions
- "What are Python decorators and how do I use them?"
- "Explain the difference between supervised and unsupervised learning"
- "What is the annual leave policy and how many days do we get?"
- "How does gradient descent work in neural networks?"
