import chromadb
import ollama
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(path="./vector_db")
collection = client.get_collection("strongman_theory")

model = SentenceTransformer("all-MiniLM-L6-v2")

while True:
    question = input("\nAsk Zack: ")

    if question.lower() == "quit":
        break

    question_embedding = model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=4
    )

    context_blocks = []
    sources = []

    for i in range(len(results["documents"][0])):
        metadata = results["metadatas"][0][i]
        document = results["documents"][0][i]

        video = metadata.get("video", "Unknown video")
        chunk = metadata.get("chunk", "Unknown chunk")
        topic = metadata.get("topic", "Unknown topic")
        url = metadata.get("url", "No URL available")

        context_blocks.append(
            f"Source: {video}, Chunk {chunk}, Topic: {topic}, URL: {url}\n{document}"
        )

        sources.append({
            "video": video,
            "chunk": chunk,
            "topic": topic,
            "url": url
        })

    context = "\n\n---\n\n".join(context_blocks)

    prompt = f"""
You are answering questions using only the Strongman Theory transcript excerpts below.

Rules:
- Answer based only on the provided context.
- If the answer is not in the context, say you do not know from these transcripts.
- Cite the source episode/chunk in your answer.
- Do not invent claims that are not supported by the context.
- Be concise but useful.

Context:
{context}

Question:
{question}
"""

    response = ollama.chat(
        model="llama3.1",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    print("\nANSWER\n")
    print(response["message"]["content"])

    print("\nSOURCES\n")

    seen = set()

    for source in sources:
        source_key = (
            source["video"],
            source["chunk"],
            source["url"]
        )

        if source_key not in seen:
            seen.add(source_key)

            print(f"- {source['video']}")
            print(f"  Chunk: {source['chunk']}")
            print(f"  Topic: {source['topic']}")
            print(f"  URL: {source['url']}")
            print()