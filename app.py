import streamlit as st
import chromadb
import ollama
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="Strongman Theory RAG",
    page_icon="💪",
    layout="wide"
)

@st.cache_resource
def load_resources():
    client = chromadb.PersistentClient(path="./vector_db")
    collection = client.get_collection("strongman_theory")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return collection, model

collection, model = load_resources()

st.title("💪 Strongman Theory RAG Assistant")
st.write("Ask questions grounded in your Strongman Theory transcript series.")

question = st.text_input(
    "Ask a question:",
    placeholder="How should I train if I only have weekends for events?"
)

n_results = st.slider(
    "Number of chunks to retrieve",
    min_value=2,
    max_value=8,
    value=4
)

if st.button("Ask") and question:
    with st.spinner("Searching transcripts and generating answer..."):
        question_embedding = model.encode(question).tolist()

        results = collection.query(
            query_embeddings=[question_embedding],
            n_results=n_results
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
                "url": url,
                "text": document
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

        st.subheader("Answer")
        st.write(response["message"]["content"])

        st.subheader("Sources")

        seen = set()

        for source in sources:
            key = (source["video"], source["chunk"], source["url"])

            if key not in seen:
                seen.add(key)

                with st.expander(f"{source['video']} — Chunk {source['chunk']}"):
                    st.write(f"**Topic:** {source['topic']}")
                    st.write(f"**URL:** {source['url']}")
                    st.write(source["text"][:1500])