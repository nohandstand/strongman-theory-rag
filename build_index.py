import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

print("Loading chunks...")

df = pd.read_csv("Chunks/transcript_chunks.csv")

print(f"{len(df)} chunks found")

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./vector_db")

collection = client.get_or_create_collection(
    name="strongman_theory"
)

for _, row in df.iterrows():

    embedding = model.encode(
        row["chunk_text"]
    ).tolist()

    collection.add(
        ids=[row["chunk_id"]],
        embeddings=[embedding],
        documents=[row["chunk_text"]],
metadatas=[{
    "video": row["video_title"],
    "topic": str(row["topic"]),
    "chunk": int(row["chunk_number"]),
    "url": str(row["url"])
}]
    )

print("Index built!")