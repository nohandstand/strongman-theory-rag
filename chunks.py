from pathlib import Path
import pandas as pd

TRANSCRIPT_DIR = Path("Transcripts")
OUTPUT_FILE = Path("Chunks/transcript_chunks.csv")

CHUNK_SIZE = 700
OVERLAP = 150

def chunk_text(text, chunk_size=700, overlap=150):
    words = text.split()
    chunks = []

    start = 0
    chunk_num = 1

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]

        chunks.append({
            "chunk_number": chunk_num,
            "text": " ".join(chunk_words)
        })

        chunk_num += 1
        start += chunk_size - overlap

    return chunks

rows = []

for file_path in TRANSCRIPT_DIR.glob("*.txt"):
    video_title = file_path.stem

    text = file_path.read_text(
        encoding="utf-8",
        errors="ignore"
    )

    chunks = chunk_text(
        text,
        CHUNK_SIZE,
        OVERLAP
    )

    for chunk in chunks:
        rows.append({
            "chunk_id": f"{video_title}_{chunk['chunk_number']:03}",
            "video_title": video_title,
            "chunk_number": chunk["chunk_number"],
            "chunk_text": chunk["text"]
        })

df = pd.DataFrame(rows)

OUTPUT_FILE.parent.mkdir(exist_ok=True)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(f"Created {len(df)} chunks")
print(f"Saved to {OUTPUT_FILE}")