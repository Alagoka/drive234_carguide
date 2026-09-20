import json
import os
import time
from sentence_transformers import SentenceTransformer
import chromadb

# ── CONFIGURATION ─────────────────────────────────────────────────────────
BASE_DIR       = r"C:\Users\user\drive234ai_project"
TRANSCRIPT_DIR = os.path.join(BASE_DIR, "data", "transcripts")
PROCESSED_DIR  = os.path.join(BASE_DIR, "data", "processed")
CHROMA_DIR     = os.path.join(BASE_DIR, "chroma_db")

CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
BATCH_SIZE = 50
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "nigeria_auto_knowledge"

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)

# ── LOAD TRANSCRIPTS ──────────────────────────────────────────────────────
print("Loading transcripts...")
transcripts = []
by_channel = {}

for filename in os.listdir(TRANSCRIPT_DIR):
    if filename.endswith(".json"):
        filepath = os.path.join(TRANSCRIPT_DIR, filename)
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                transcripts.append(data)
                
                # Count channels efficiently during the load phase
                ch = data.get("channel", "Unknown")
                by_channel[ch] = by_channel.get(ch, 0) + 1
        except Exception as e:
            print(f"  [ERROR] Failed to load {filename}: {e}")

print(f"Loaded {len(transcripts)} transcripts")
for ch, count in by_channel.items():
    print(f"  {ch}: {count} transcripts")

# ── CHUNKING ──────────────────────────────────────────────────────────────
def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk_words = words[i:i + chunk_size]
        if len(chunk_words) < 30:
            continue
        chunks.append(" ".join(chunk_words))
    return chunks

print(f"\nChunking transcripts (Size: {CHUNK_SIZE}, Overlap: {CHUNK_OVERLAP})...")
all_chunks = []
chunk_channel_counts = {}

for transcript in transcripts:
    video_id = transcript["id"]
    title    = transcript["title"]
    channel  = transcript["channel"]
    url      = transcript["url"]
    date     = transcript.get("date", "unknown")
    text     = transcript.get("transcript", "")

    if not text.strip():
        print(f"  [SKIPPING] Empty transcript: {title[:50]}")
        continue

    chunks = chunk_text(text)
    
    # Track chunks per channel
    chunk_channel_counts[channel] = chunk_channel_counts.get(channel, 0) + len(chunks)

    for i, chunk in enumerate(chunks):
        all_chunks.append({
            "chunk_id"      : f"{video_id}_{i:03d}",
            "text"          : chunk,
            "source_channel": channel,
            "source_title"  : title,
            "source_url"    : url,
            "source_date"   : date,
            "video_id"      : video_id,
            "chunk_index"   : i
        })

    print(f"  [{channel}] {title[:50]} → {len(chunks)} chunks")

print(f"\nTotal chunks created: {len(all_chunks)}")

# Save chunks to file
chunks_path = os.path.join(PROCESSED_DIR, "all_chunks.json")
with open(chunks_path, "w", encoding="utf-8") as f:
    json.dump(all_chunks, f, indent=2, ensure_ascii=False)
print(f"Chunks saved to: {chunks_path}")

# ── EMBEDDING ─────────────────────────────────────────────────────────────
print("\nLoading embedding model...")
embedder = SentenceTransformer(EMBEDDING_MODEL)
print("Embedding model ready.")

# ── CHROMADB ──────────────────────────────────────────────────────────────
print("\nConnecting to ChromaDB...")
client     = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)
print(f"Collection ready. Current count: {collection.count()}")

# ── STORE IN BATCHES ──────────────────────────────────────────────────────
print(f"\nEmbedding and storing {len(all_chunks)} chunks...")
start_time = time.time()

for i in range(0, len(all_chunks), BATCH_SIZE):
    batch = all_chunks[i:i + BATCH_SIZE]

    ids        = [c["chunk_id"] for c in batch]
    texts      = [c["text"] for c in batch]
    metadatas  = [{
        "source_channel": c["source_channel"],
        "source_title"  : c["source_title"],
        "source_url"    : c["source_url"],
        "source_date"   : c["source_date"],
        "video_id"      : c["video_id"],
        "chunk_index"   : c["chunk_index"]
    } for c in batch]

    # Generate embeddings
    embeddings = embedder.encode(texts, show_progress_bar=False).tolist()

    # Use upsert instead of manually checking for existing IDs
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    batch_num = (i // BATCH_SIZE) + 1
    total_batches = (len(all_chunks) + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"  Batch {batch_num}/{total_batches} processed.")

elapsed = round(time.time() - start_time, 1)

# ── FINAL REPORT ──────────────────────────────────────────────────────────
final_count = collection.count()
print("\n" + "=" * 60)
print(f"EMBEDDING COMPLETE in {elapsed} seconds")
print(f"  Total chunks in ChromaDB: {final_count}")

for ch, count in chunk_channel_counts.items():
    print(f"  {ch}: {count} chunks")

print("\nTesting retrieval...")
test_query = "best car to buy in Nigeria under 5 million naira"
test_embedding = embedder.encode(test_query).tolist()
results = collection.query(
    query_embeddings=[test_embedding],
    n_results=3
)

print(f"  Query: {test_query}")
print("  Top results:")
for j, (doc, meta) in enumerate(zip(results["documents"][0], results["metadatas"][0])):
    print(f"    {j+1}. [{meta['source_channel']}] {meta['source_title'][:50]}")
    print(f"       {doc[:100]}...")

print("\nChromaDB saved to: chroma_db/")
print("Next step: python rag_engine.py")
print("\nDone!")