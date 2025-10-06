# view_database_qpset.py
# pip install -U chromadb

import json
import chromadb

# ── 1️⃣ Connect to your persistent database ─────────────────────────────
client = chromadb.PersistentClient(path="./chatbot_chroma_db")

# ── 2️⃣ Load the collection ──────────────────────────────────────────────
COLLECTION_NAME = "chatbot_qp_set"
collection = client.get_collection(COLLECTION_NAME)

# ── 3️⃣ Fetch all stored data ────────────────────────────────────────────
# We request documents (your "text"), metadatas, and embeddings
data = collection.get(include=["documents", "metadatas", "embeddings"])

print(f"\n📊 Total Records in '{COLLECTION_NAME}': {len(data['ids'])}\n")

# ── 4️⃣ Nicely print each record ─────────────────────────────────────────
for i, cid in enumerate(data["ids"]):
    print(f"ID: {cid}")
    print(f"Text: {data['documents'][i]}")

    meta = data["metadatas"][i] or {}
    # Pretty-print metadata as JSON for readability
    print("Metadata:")
    print(json.dumps(meta, indent=4, ensure_ascii=False))

    emb = data["embeddings"][i]
    print(f"Embedding length: {len(emb) if emb is not None else 0}")
    print("-" * 90)
