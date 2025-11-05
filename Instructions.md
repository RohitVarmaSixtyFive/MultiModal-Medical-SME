## Architecture Flow and Instructions

**User Query** → app.py (Streamlit UI)

**HTTP POST** → main.py /chat endpoint

**LangGraph Agent** → graph.py
- Generates standalone query
- Routes to retrieval or chat
- Calls retrieve_text_context tool

**RAG Pipeline** → retriever.py
- Hybrid search (dense + sparse BM25)
- Reranking with BAAI/bge-reranker-base
- Context assembly with Docstore

**LLM Generation** → models.py
- Gemini (text-only) or MedGemma (multimodal)

**Response** → Back to Streamlit

---

#### Terminal 1: Start backend
```python main.py```

#### Terminal 2: Start frontend
```streamlit run app.py```

#### Terminal 3 (Optional): Start MedGemma server if using images
```python src/expert_servers/medgemma_server.py```

#### Verify milvus database
```python src/utils/check_milvus.py```
