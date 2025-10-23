[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/PHuQlbNP)


# Gemini suggested directory structure
```
patho-agent-project/
│
├── 📂 data/
│   ├── 📂 corpus/                # Your raw source documents (PDFs, DOCX, etc.)
│   │   ├── textbook_chapter1.pdf
│   │   └── cdc_guidelines.docx
│   ├── 📂 processed/             # Stores intermediate files, like chunked text
│   └── 📂 vector_store/          # For local vector databases (ChromaDB, FAISS)
│
├── 📂 docs/
│   ├── project_report.md         # Your detailed report [cite: 86]
│   └── architecture_diagram.png  # Your system/workflow diagram [cite: 88]
│
├── 📂 src/
│   ├── 📂 patho_agent/           # This is your main Python package
│   │   ├── 📂 api/               # Code for your FastAPI server [cite: 76, 77]
│   │   │   ├── __init__.py
│   │   │   ├── endpoints.py    # API routes for chat, doc generation, etc.
│   │   │   ├── schemas.py      # Pydantic models for request/response validation
│   │   │   └── server.py       # Main application entry point
│   │   │
│   │   ├── 📂 agent/             # Core agent logic, planning, and routing [cite: 53]
│   │   │   ├── __init__.py
│   │   │   ├── agent.py        # The main agent definition and reasoning loop
│   │   │   ├── prompts.py      # Centralized storage for all your prompts [cite: 60, 62]
│   │   │   └── tools/          # Directory for individual tools [cite: 70]
│   │   │       ├── __init__.py
│   │   │       ├── document_generator.py # Tool for creating DOCX/PDFs [cite: 72]
│   │   │       ├── email_sender.py       # Tool for email automation [cite: 73]
│   │   │       └── knowledge_base.py     # Tool for RAG-based Q&A [cite: 71]
│   │   │
│   │   ├── 📂 rag_pipeline/      # All components for the RAG system [cite: 6]
│   │   │   ├── __init__.py
│   │   │   ├── chunking.py     # Logic for chunking strategies [cite: 36]
│   │   │   ├── embed.py        # Code for generating embeddings [cite: 42]
│   │   │   ├── retrieve.py     # Logic for retrieval, reranking, hybrid search [cite: 68]
│   │   │   └── supported_formats.py # Logic to handle different document types [cite: 28]
│   │   │
│   │   ├── 📂 core/              # Shared utilities and configuration
│   │   │   ├── __init__.py
│   │   │   └── config.py       # To manage settings and API keys
│   │   │
│   │   └── __init__.py
│
├── 📂 notebooks/                 # For experimentation and analysis
│   ├── 1_data_exploration.ipynb  # For initial experiments with your data
│   ├── 2_embedding_model_evaluation.ipynb # To test/evaluate embedding models [cite: 43]
│   └── 3_prompt_engineering.ipynb # To design and test prompts [cite: 61]
│
├── 📂 scripts/
│   └── ingest_data.py            # Script to run the full data ingestion pipeline [cite: 40]
│
├── 📂 tests/                     # For unit and integration tests
│   ├── test_agent.py
│   └── test_rag_pipeline.py
│
├── .env                          # To store secret environment variables (e.g., API keys)
├── .gitignore                    # To specify files for Git to ignore
├── README.md                     # Project overview and setup instructions [cite: 87]
└── requirements.txt              # List of all Python dependencies for the project
```