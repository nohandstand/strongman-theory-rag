# Strongman Theory RAG Assistant
![Application Screenshot](screenshots/app_demo.png)

Built using:
- Python
- ChromaDB
- Sentence Transformers
- Ollama
- Streamlit

Features:
- Semantic search
- Retrieval-Augmented Generation (RAG)
- Source citations
- Local LLM inference

Architecture:
Transcripts → Chunks → Embeddings → ChromaDB → Ollama → Streamlit

Example Questions

- How many times per week should I train?
- How should I assess weaknesses?
- What are the seven event categories?
- How should I train if I only have weekends for events?