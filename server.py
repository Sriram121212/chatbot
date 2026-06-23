import os, shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from rag_engine import get_store, generate_answer, check_ollama, OLLAMA_MODEL

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="DocMind API v2")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.on_event("startup")
def reload_existing_pdfs():
    store = get_store()
    for filename in os.listdir(UPLOAD_DIR):
        if filename.lower().endswith(".pdf"):
            path = os.path.join(UPLOAD_DIR, filename)
            try:
                store.add_document(filename, path)
                print(f"[startup] Reloaded: {filename}")
            except Exception as e:
                print(f"[startup] Failed to reload {filename}: {e}")

@app.get("/")
def root():
    return FileResponse("static/index.html")

@app.get("/ollama-status")
def ollama_status():
    status = check_ollama()
    status["recommended_model"] = OLLAMA_MODEL
    return status

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")
    store = get_store()
    if file.filename in store.list_docs():
        return {"status": "already_loaded", "doc": file.filename, "total_docs": len(store.list_docs())}
    save_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    num_chunks = store.add_document(file.filename, save_path)
    return {"status": "ok", "doc": file.filename, "chunks_indexed": num_chunks, "total_docs": len(store.list_docs())}

@app.get("/docs")
def list_docs():
    return {"docs": get_store().list_docs()}

class ChatRequest(BaseModel):
    question: str
    top_k: int = 5

@app.post("/chat")
def chat(req: ChatRequest):
    store = get_store()
    if not store.list_docs():
        return {"answer": "Please upload at least one PDF document first.", "sources": []}
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty.")
    contexts = store.search(req.question, top_k=req.top_k)
    return generate_answer(req.question, contexts)

@app.delete("/reset")
def reset():
    import rag_engine
    rag_engine._store = rag_engine.VectorStore()
    shutil.rmtree(UPLOAD_DIR, ignore_errors=True)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    return {"status": "reset"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
