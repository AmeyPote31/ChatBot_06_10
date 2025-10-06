# rag_bot_chromadb.py
# Offline RAG chatbot using ChromaDB embeddings + Ollama LLM + short-term memory
# - Top-k retrieval from ChromaDB
# - Optional augmentation: definitions
# - Short-term session memory (2–5 turns)
# - LLM generation via Ollama

import os
import re
import threading
from collections import deque, defaultdict
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
import ollama

# ---------------------------
# Config
# ---------------------------
CHROMA_PATH = "./chatbot_chroma_db"
COLLECTION_NAME = "chatbot_qp_set"
EMBED_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "gemma3"

TOP_K = 5
MIN_CONFIDENCE = 0.2
HISTORY_TURNS = 1
MAX_HISTORY_MESSAGES = HISTORY_TURNS * 2

GREETINGS = {"hi", "hello", "hey", "hii", "howdy", "yo",
             "good morning", "good afternoon", "good evening"}

# ---------------------------
# Initialize ChromaDB
# ---------------------------
client = chromadb.PersistentClient(path=CHROMA_PATH)
try:
    collection = client.get_collection(COLLECTION_NAME)
except:
    collection = client.create_collection(name=COLLECTION_NAME)

# ---------------------------
# Embedding model
# ---------------------------
embedder = SentenceTransformer(EMBED_MODEL)

# ---------------------------
# Utility functions
# ---------------------------
def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()

def is_greeting(q: str) -> bool:
    ql = q.strip().lower()
    return any(ql == g or ql.startswith(g + " ") for g in GREETINGS)

# ---------------------------
# Short-term memory store
# ---------------------------
MEMORY: dict[str, deque] = defaultdict(lambda: deque(maxlen=MAX_HISTORY_MESSAGES))
MEM_LOCK = threading.Lock()

def get_session_id(req) -> str:
    data = req.get_json(silent=True) or {}
    sid = (data.get("session_id")
           or req.headers.get("X-Session-Id")
           or req.cookies.get("session_id")
           or req.remote_addr
           or "default")
    return str(sid)

def serialize_history(history: deque) -> str:
    lines = []
    for m in history:
        role = m.get("role", "user")
        content = normalize_ws(m.get("content", ""))
        if not content:
            continue
        prefix = "User" if role == "user" else "Assistant"
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines)

def expand_query_with_history(question: str, history: deque, max_user_utts: int = 3) -> str:
    recent_user_msgs = [m["content"] for m in list(history)[-max_user_utts*2:] if m.get("role") == "user"]
    tail = " ".join(recent_user_msgs[-max_user_utts:])
    q = question if question in tail else f"{tail} {question}".strip()
    return normalize_ws(q)

# ---------------------------
# ChromaDB Retrieval
# ---------------------------
def retrieve_chunks(query: str, top_k: int = TOP_K):
    q_emb = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True).tolist()
    
    results = collection.query(
        query_embeddings=q_emb,
        n_results=top_k
    )
    
    chunks = []
    scores = []
    if results and results["ids"]:
        for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
            # Convert distance → similarity
            similarity = 1 / (1 + dist)
            chunks.append(f"{doc} (Module: {meta.get('module')}, Feature: {meta.get('feature')}, Action: {meta.get('action')})")
            scores.append(similarity)
    return chunks, scores


# ---------------------------
# Generation
# ---------------------------
def generate_answer(query: str, context_chunks: list[str], history_str: str) -> str:
    system = (
        "You are a polite, professional assistant for the eAssessment application. "
        "Answer using the provided context. "
        "Explain in detail. "
        "Use short, clear sentences, bullet points if necessary, and do not invent any features."
    )

    context_str = "\n".join([f"- {normalize_ws(c)}" for c in context_chunks])
    user = (
        f"Conversation so far:\n{history_str}\n\n"
        f"Knowledge base context:\n{context_str}\n\n"
        f"User question: {query}\n\n"
        "Answer clearly and concisely."
    )

    resp = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]
    )
    return resp["message"]["content"].strip()

# ---------------------------
# Flask API
# ---------------------------
app = Flask(__name__)
CORS(app)

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Question is required"}), 400

    session_id = get_session_id(request)

    with MEM_LOCK:
        history = MEMORY[session_id]

    if is_greeting(question):
        answer = "Hello! How can I help you navigate the eAssessment app?"
        with MEM_LOCK:
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": answer})
        return jsonify({"answer": answer, "session_id": session_id})

    expanded_query = expand_query_with_history(question, history, max_user_utts=3)
    context_chunks, scores = retrieve_chunks(expanded_query, top_k=TOP_K)

    if not context_chunks or max(scores, default=0) < 0.1:
        answer = "I couldn’t find relevant steps. I can only help with navigation inside the eAssessment app."

    else:
        history_str = serialize_history(history)
        answer = generate_answer(question, context_chunks, history_str)

    with MEM_LOCK:
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})

    return jsonify({"answer": answer, "session_id": session_id})

@app.route("/reset", methods=["POST"])
def reset():
    data = request.get_json(force=True) or {}
    session_id = data.get("session_id") or get_session_id(request)
    with MEM_LOCK:
        if session_id in MEMORY:
            MEMORY[session_id].clear()
    return jsonify({"ok": True, "session_id": session_id})

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"ok": True})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
