import chromadb
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(path="./vector_db")

collection = client.get_collection("strongman_theory")

model = SentenceTransformer("all-MiniLM-L6-v2")

while True:

    question = input("\nAsk Zack: ")

    if question.lower() == "quit":
        break

    embedding = model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[embedding],
        n_results=3
    )

    print("\nTOP MATCHES\n")

    for i in range(len(results["documents"][0])):

        print("=" * 80)

        print(
            results["metadatas"][0][i]["video"]
        )

        print()

        print(
            results["documents"][0][i][:500]
        )

        print()