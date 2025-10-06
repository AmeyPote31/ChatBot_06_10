
# createdatabase.py
# -----------------
# pip install -U chromadb sentence-transformers

import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb

# === 1️⃣ Paths & Files ===
BASE_DIR = Path(r"C:\Amey\E drive\Amey\Projects\chatbot_chromadb")
MASTER_FILE = BASE_DIR / "master.json"
DB_PATH = BASE_DIR / "chatbot_chroma_db"  # <-- folder for Chroma DB

# === 2️⃣ Load Master Dataset ===
with MASTER_FILE.open("r", encoding="utf-8") as f:
    chunks = json.load(f)

# === 3️⃣ Init Chroma ===
client = chromadb.PersistentClient(path=str(DB_PATH))
collection_name = "chatbot_qp_set"

# Drop collection to avoid duplicates (idempotent update)
if collection_name in [c.name for c in client.list_collections()]:
    client.delete_collection(name=collection_name)

collection = client.create_collection(name=collection_name)

# === 4️⃣ Embedding Model ===
EMBED_MODEL = "all-MiniLM-L6-v2"
embedder = SentenceTransformer(EMBED_MODEL)

# === 5️⃣ Prepare data & Flatten ===
ids, texts, metadatas = [], [], []
for chunk in chunks:
    meta = chunk.get("metadata", {}).copy()

    # 🔹 Flatten lists into strings (for Chroma metadata storage)
    for field in ["aliases", "allowed_roles", "related_definitions"]:
        if field in meta:
            if isinstance(meta[field], list):
                meta[field] = ", ".join(map(str, meta[field]))
            elif not isinstance(meta[field], str):
                meta[field] = str(meta[field])

    ids.append(chunk["id"])
    texts.append(chunk["text"])
    metadatas.append(meta)

# === 6️⃣ Generate embeddings & Insert ===
embeddings = embedder.encode(texts, show_progress_bar=True).tolist()

collection.add(
    ids=ids,
    documents=texts,
    metadatas=metadatas,
    embeddings=embeddings,
)

print(f"✅ Inserted {len(chunks)} records into Chroma collection '{collection_name}'.")