[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/PHuQlbNP)

# Major Project: Subject Matter Expert AI Agent (Pathology - Infectious Diseases)

## 1. Project Overview and Goal

This project aims to develop a sophisticated Retrieval-Augmented Generation (RAG) system acting as a Subject Matter Expert (SME) in the domain of Pathology, with a specific focus on Infectious Diseases. The final system is envisioned as a multi-agent platform capable of expert Q&A, generating quizzes and reports (including images), assisting in diagnosis, and interacting via a chat interface. Key technical requirements include leveraging RAG, agentic workflows, and tool-calling capabilities.

## 2. Data Foundation: Corpus and Metadata

The knowledge base for the SME agent was constructed using a curated set of documents relevant to infectious diseases, organized within the `data/corpus/` directory. Each document is meticulously cataloged in `metadata.json` files, specifying source details, subject matter, context, and publication dates where available.

### 2.1. Textbooks and Web Sources

These sources provide foundational theoretical knowledge.

* **`harrisons_infectious_diseases.pdf`**: A core clinical reference derived from Harrison's Principles of Internal Medicine, offering comprehensive details on pathophysiology, diagnosis, and treatment. Metadata includes authors Dennis L. Kasper and Anthony S. Fauci. Image extraction was deemed necessary.
* **`clinical_infectious_disease.pdf`**: The second edition of this text serves as a clinical reference focusing on diagnosis, management, and case-based approaches across various organ systems. Edited by David Schlossberg. Image extraction was required.
* **`gutenberg_diseases.url`**: A historical text, "Diseases and Its Causes" by William Thomas Councilman, sourced from Project Gutenberg. This provides broader context on the study of infectious diseases. No image extraction was needed.

### 2.2. Case Studies

These sources offer practical, real-world examples vital for diagnostic assistance and generating relevant learning materials.

* **`Paediatric_Infectious_Diseases_Guide.pdf`**: A textbook containing various case studies focused on pediatric infectious diseases. Image extraction was not required for this source.
* **`ScienceDirect "IDCases" Journal Articles (approx. 2000 PDFs)`**: A large volume of individual case reports downloaded from the ScienceDirect journal "IDCases". These provide a diverse set of recent, specific examples. Image extraction was not required.


## 3. Data Processing and Preparation Pipeline

An automated pipeline was developed to ingest, clean, structure, and prepare the raw data for embedding and indexing. This pipeline consists of several stages with comprehensive error logging, writing detailed execution information and errors to `logs/pipeline.log`.

### 3.1. Ingestion and Initial Parsing

This handles the conversion of diverse source formats into standardized, clean Markdown. It reads metadata associated with each file to determine the appropriate parsing strategy.

* **Parser Selection Logic:**
    * **Landing AI:** Chosen for the primary textbooks because image extraction is needed. This library effectively handles potentially large PDF documents and extracts both textual content and associated images. Extracted images are saved and metadata linking images to their source document context is preserved.
    * **Docling:** Selected for all case study PDFs and ScienceDirect articles image extraction is not needed. Docling provides robust text extraction capabilities, converting PDF content into structured Markdown suitable for subsequent chunking.
    * **Beautiful Soup Library:** Utilized for the Project Gutenberg URL to scrape the HTML content and convert it into structured Markdown.
    * **Standard Parsers:** A suite of basic parsers using python libraries serves as a fallback mechanism for formats not covered by the primary tools or in case of failures.
* **Text Cleaning:** Text cleaning is applied post-parsing to normalize whitespace, fix potential encoding issues, and remove minor parsing artifacts.
* **Output:** Cleaned text content is saved as `.md` files in structured subdirectories within `data/processed/`.

### 3.2. Chunking and Structuring

The next step segments the processed Markdown files into smaller, manageable units suitable for embedding and retrieval. It employs distinct strategies tailored to the nature of the content, justifying the approach based on intended use cases.

* **Pre-Chunking Processing:** Before splitting, a pre-chunking cleanup function applies transformations: text is lowercased, and non-informative content (identified patterns for page numbers, repeating headers/footers, bibliographies, tables of contents) is removed using regular expressions. Simple consecutive line deduplication is also performed.
* **Tokenization:** Crucially, chunk sizes are calculated using the tokenizer associated with the chosen embedding model (`pritamdeka/S-PubMedBert-MS-MARCO`). This ensures consistency between the chunking process and the subsequent embedding generation.

* **Chunking Strategy 1: Textbooks (Fixed-Size Hierarchical)**
    * **Rationale:** To enable "small-to-big" retrieval, where a specific factual snippet (small chunk) can be retrieved along with its surrounding context (larger parent chunks) for better understanding and generation.
    * **Implementation:** Uses LangChain's `RecursiveCharacterTextSplitter`. This splitter respects semantic boundaries like paragraphs and sentences where possible before falling back to fixed-size cuts. It generates nested chunks at three granularities: 2048, 1024, and 512 tokens, using a 50-token overlap to maintain continuity.
    * **Output Structure:** The final indexed unit is the 512-token chunk. Its JSON representation includes the full text content of its corresponding 1024-token and 2048-token parent chunks as metadata fields.

* **Chunking Strategy 2: Case Studies (Docstore Hierarchy)**
    * **Rationale:** Case studies often benefit from retrieving the *entire case context* for analysis. However, storing potentially massive full case texts directly in the vector database exceeds limits and harms retrieval efficiency. The Docstore approach separates the searchable index (small, semantic chunks) from the large document storage.
    * **Implementation:**
        1.  Uses LangChain's `MarkdownHeaderTextSplitter` to first divide the document based on  Header 1, isolating each complete case report.
        2.  A unique UUID is generated for each full case report block.
        3.  This ID and the full text of the case report are stored as a key-value pair in a separate JSON file: `data/docstore/case_studies.json`. This file acts as the Document Store (Docstore).
        4.  Each case report block is further split using `MarkdownHeaderTextSplitter` based on Headings 2 and 3. This creates smaller, semantically meaningful chunks (e.g., "Patient History," "Diagnosis," "Treatment Plan").
    * **Output Structure:** The final indexed unit is the semantic child chunk. Its JSON representation includes its own header metadata, and crucially, the `case_block_id` which acts as a pointer to the full case text in the Docstore.

* **Image Data:** Image data is not chunked. Instead, the `image_metadata.json` file generated during the parsing stage serves as the direct source for the indexing script. Each entry contains a reference to the saved image file and its associated caption, which is treated as a single document for embedding.

## 4. Vector Embedding and Indexing

This stage converts the textual chunks into numerical vectors and stores them, along with their associated metadata, in a specialized vector database optimized for similarity search.

### 4.1. Embedding Model

* **Model:** `pritamdeka/S-PubMedBert-MS-MARCO`
* **Rationale:** This model was selected as a significant improvement over using a base BERT model (like BioClinicalBERT) with simple mean pooling. It is a Sentence Transformer, meaning it was explicitly fine-tuned on sentence pair tasks (using PubMed abstracts and MS MARCO data) to produce embeddings where semantic similarity corresponds to vector proximity. This is ideal for RAG retrieval. Its domain-specific training on PubMed aligns well with the project's medical focus.

### 4.2. Vector Database: Milvus

* **Choice:** Milvus was chosen as it is a project requirement, a popular open-source vector database, and offers robust performance and scalability.
* **Deployment:** The system is configured to connect to a Milvus instance managed locally  within the project structure at `data/milvus_db/`. This ensures project portability and avoids reliance on hidden system directories.

### 4.3. Milvus Collection Schemas

Two distinct collections were designed to accommodate the different metadata structures resulting from the chunking strategies.

* **Collection 1: `pathology_textbooks`**
    * **Purpose:** Stores textbook knowledge, enabling retrieval of specific facts with broader context.
    * **Schema Fields:**
        * `chunk_id` (VARCHAR, Primary Key): UUID for the 512-token chunk.
        * `source_file` (VARCHAR): Name of the original PDF/URL.
        * `content` (VARCHAR): The 512-token text.
        * `parent_chunk_1024` (VARCHAR): Full text of the 1024-token parent.
        * `parent_chunk_2048` (VARCHAR): Full text of the 2048-token parent.
        * `content_embedding` (FLOAT_VECTOR, dim=768): Normalized embedding of the `content` field.
        * `bm25_embedding` (SPARSE_VECTOR): Sparse embedding for keyword-based retrieval (BM25).


* **Collection 2: `pathology_case_studies`**
    * **Purpose:** Stores semantic sections of case studies, enabling retrieval of specific details while allowing access to the full case context via the Docstore.
    * **Schema Fields:**
        * `chunk_id` (VARCHAR, Primary Key): UUID for the semantic child chunk (e.g., `## Diagnosis` content).
        * `source_file` (VARCHAR): Name of the original PDF.
        * `case_header` (VARCHAR): Text of the parent `# Header 1`.
        * `content_metadata_json` (VARCHAR): JSON string capturing the chunk's own headers (e.g., `{"header2": "Diagnosis"}`).
        * `content` (VARCHAR): Text content of the semantic child chunk.
        * `case_block_id` (VARCHAR): UUID linking to the full case text in `data/docstore/case_studies.json`.
        * `content_embedding` (FLOAT_VECTOR, dim=768): Normalized embedding of the `content` field.
        * `bm25_embedding` (SPARSE_VECTOR): Sparse embedding for keyword-based retrieval (BM25).
    
* **Collection 3: `pathology_images`**
    * **Purpose:** Stores embeddings of image captions to enable semantic search for relevant images.
    * **Schema Fields:**
        * `image_id` (VARCHAR, Primary Key): UUID for the image entry.
        * `image_path` (VARCHAR): Filesystem path to the saved image.
        * `caption_text` (VARCHAR): The descriptive caption associated with the image.
        * `caption_embedding` (FLOAT_VECTOR, dim=768): Normalized embedding of the `caption_text` field.
        * `bm25_embedding` (SPARSE_VECTOR): Sparse embedding for keyword-based retrieval (BM25).

* **Indexing:** For all three collections, two indexes each are created:
    * An AUTOINDEX (automatically optimized HNSW-based) index (`vector_index`) on the `content_embedding` field using the L2 distance metric.
    * A SPARSE_INVERTED_INDEX (`sparse_index`) on the `bm25_embedding` field for efficient keyword-based (BM25) searches using Inner Product metric.

## 5. RAG Retrieval Pipeline

The `RAGRetriever` class encapsulates the logic for querying the indexed data, refining results, and preparing context suitable for feeding into a large language model (LLM).

### 5.1. Retrieval

* **Query Embedding:** The input user query is first embedded using the same `S-PubMedBert-MS-MARCO` model and L2 normalization applied during indexing. Additionally, a sparse BM25 embedding is generated for keyword-based retrieval.
* **Milvus Search:** The search performs a hybrid (sparse and vector) similarity search against the specified Milvus collections. For text (`textbooks`, `case_studies`), it retrieves an initial set of `RETRIEVAL_TOP_K = 20` candidates. For images, it searches the `pathology_images` collection based on caption similarity.


### 5.2. Reranking

* **Rationale:** Initial vector similarity search (retrieval) prioritizes semantic closeness based on the embedding space but may not perfectly capture the nuanced relevance to the specific query. Reranking adds a second, more computationally intensive step to refine the order based on direct query-document comparison.
* **Model:** `BAAI/bge-reranker-base`, a CrossEncoder model.
* **Implementation:** The rerank results method takes the Top-K candidates from Milvus. It constructs pairs of `(query, candidate_content)` which are passed to the `bge-reranker` model, which outputs a relevance score for each pair. The candidates are then re-sorted based on these scores, and the final `RERANKER_TOP_N = 5` results are selected.

### 5.3. Context Assembly

* **Textbook Context:** For results originating from the `pathology_textbooks` collection, the full text stored in the `parent_chunk_2048` field is used as the final context.
* **Case Study Context:** For results from the `pathology_case_studies` collection, the `case_block_id` is extracted. This ID is used as a key to look up the corresponding full case report text from the in-memory Docstore. This retrieved full text serves as the final context.
* **Image Context:** For image results, the `image_path` is included in the output to allow the LLM or downstream application to reference or display the image alongside its caption.



## 6. The AI Agent Architecture (LangGraph)

The core logic of the SME is orchestrated by an agentic workflow built with **LangGraph**. This stateful graph manages the flow of information, coordinates tools, and makes decisions to fulfill the user's request.

### 6.1. Agent State

The agent's "memory" at each step is defined by the `AgentState`. This state object is passed between nodes and tracks:

  * `messages`: The full chat history.
  * `standalone_query`: The user's latest query, rewritten to be self-contained.
  * `context`: The textual and image context retrieved from the RAG pipeline.
  * `task_type`: The agent's understanding of the user's goal (e.g., `answer_medical_question`, `generate_quiz`, `chat`, `generate_report`, `diagnosis`).
  * `raw_answer`: The unformatted output from the generation LLM.
  * `image_base64`: The user-uploaded image, if any.
  * Flags for export (`needs_export`, `export_format`), email (`needs_email`, `recipient_email`), and reasoning (`needs_reasoning`).

### 6.2. Nodes and Workflow

The agent's workflow is a directed graph where nodes represent computational steps and edges represent the transition between them.

1.  **`input_guardrail`**: The entry point. A moderator LLM (`MODERATOR_LLM`) inspects the user query for prompt injection or safety violations. Malicious queries are rejected.
2.  **`generate_standalone_query`**: Rewrites the user's query using a `QUERY_GEN_LLM` to incorporate context from chat history, making it understandable without previous messages.
3.  **`agent_router`**: A critical decision-making node. This "dispatcher" (`ROUTING_LLM`) analyzes the standalone query and sets the `AgentState` flags, determining:
      * `task_type`: What tool to use (e.g., `diagnosis`, `generate_report`).
      * `doc_scope`: What to search for (e.g., `textbooks`, `case_studies`, `both`).
      * `needs_reasoning`: Whether the query is complex and requires a step-by-step plan.
      * `needs_export` / `needs_email`: If the user asked to save or send the result.
4.  **`retrieve_context`**: Executes the RAG pipeline (described in Section 5) based on the `doc_scope` set by the router.
5.  **`multi_step_reasoning`**: **(Conditional)** If the router flagged the query as complex (`needs_reasoning=True`), this node uses a `REASONING_LLM` to generate a Chain of Thought (CoT) plan. This plan is *added* to the context to guide the generation model.
6.  **`generate_answer`**: Executes the generation tool (from `tools.py`) selected by the router (e.g., `answer_medical_question`). It receives the full context, which now includes RAG results *and* the CoT plan (if one was made).
7.  **`chat`**: A fallback node for simple, non-medical conversation.
8.  **`format_answer`**: Takes the `raw_answer` from the generation node and uses a `FORMATTER_LLM` to clean it into presentation-ready Markdown. It also rewrites local image paths to be web-accessible URLs for the frontend.
9.  **`export_document` / `send_email`**: **(Conditional)** If the user requested an export or email, these nodes are triggered after formatting to generate the requested files (PDF, DOCX, PPTX) or send the email.

## 7. LLM-Core and Expert Systems

This project uses a multi-LLM, multi-server architecture to delegate tasks to the most suitable model, as defined in `src/llm_core/models.py`.

### 7.1. LLM Core (`models.py`)

A suite of different Google Gemini models is used, each provisioned for a specific task:

  * **`gemini-2.5-flash-lite`**: Used for fast, low-latency tasks like moderation (`MODERATOR_LLM`), query rewriting (`QUERY_GEN_LLM`), and simple chat (`CHAT_LLM`).
  * **`gemini-2.5-flash`**: Used for more complex tasks requiring higher reasoning, such as routing (`ROUTING_LLM`), formatting (`FORMATTER_LLM`), and generating the core medical/text-based answers (`MEDIC_EXPERT_TEXT_LLM`).

### 7.2. Expert Server: MedGemma (`medgemma_server.py`)

  * **Purpose**: To provide multi-modal (image + text) understanding for pathology images.
  * **Model**: `google/medgemma-4b-it`.
  * **Architecture**: A standalone FastAPI server (on **port 8001**) that wraps the MedGemma model.
  * **Function**: It exposes `/generate_with_image` and `/generate_text_only` endpoints. The main agent interacts with this server via a custom `ChatMedGemma` LangChain wrapper (`MEDIC_EXPERT_IMAGE_LLM`), allowing the agent to seamlessly handle queries that include pathology images.

### 7.3. Expert Server: Presentation (`presentation_server.py`)

  * **Purpose**: To generate PowerPoint presentations with unique slide-level images.
  * **Architecture**: A standalone FastAPI server (on **port 8002**).
  * **Function**: This server is called by the `export_to_pptx` tool.
    1.  The agent first uses a `PRESENTATION_LLM` (Gemini) to convert the Markdown answer into a structured JSON of `[{"title": "...", "content": "..."}]` slides.
    2.  This JSON is sent to the presentation server.
    3.  The server uses the **Napkin AI** CLI tool to generate a unique, stylized *image* for each slide's content.
    4.  It then assembles these generated images into a `.pptx` file (and a `.pdf` version) and returns the file paths.

## 8.  Agent Tools and Capabilities

The `src/agent/tools.py` file defines the specific capabilities the LangGraph agent can invoke.

  * **Generation Tools**: These are the primary SME functions called by the `generate_answer` node. They intelligently select the correct backend LLM based on the input:
      * If an image is provided (from upload), it uses `MEDIC_EXPERT_IMAGE_LLM` (MedGemma).
      * If only text is provided, it uses `MEDIC_EXPERT_TEXT_LLM` (Gemini).
      * Tools include: `answer_medical_question`, `generate_quiz`, `generate_report`, `diagnosis`.
  * **Export Tools**:
      * `export_to_pdf` / `export_to_docx`: Use `pypandoc` and `markdown-pdf` to generate documents (via `document_generator.py`) and return a download link.
      * `export_to_pptx`: The complex tool that orchestrates the `PRESENTATION_LLM` (for JSON structure) and the `presentation_server` (for image-based slide generation).
  * **Email Tool**:
      * `send_email`: (from `email_sender.py`) Sends the formatted response via email using configured SMTP credentials. If an export was also requested, it automatically attaches the generated file.

## 9. Application Interface (FastAPI + Streamlit)

The agent is served via a full-stack web application.

### 9.1. Backend (`main.py`)

  * **Framework**: FastAPI (on **port 8080**).
  * **Entry Point**: Hosts the compiled LangGraph agent.
  * **Endpoints**:
      * **`/chat/stream`**: The primary endpoint. It accepts a query/image and streams the agent's execution progress (e.g., `{"type": "node", "node": "retrieve_context"}`) followed by the final answer (`{"type": "response", ...}`).
      * **`/download/{filename}`**: Serves the files generated by the export tools from the `data/exports` directory.
      * **`/feedback`**: A webhook to collect user feedback (thumbs up/down and comments) using the `FeedbackCollector`.
      * **`/static/images`**: Serves images from the RAG corpus (`data/processed/images`) so they can be displayed in the frontend.

### 9.2. Frontend (`app.py`)

  * **Framework**: Streamlit.
  * **Function**: A user-friendly chat interface ("🔬 PathoGPT").
  * **Features**:
      * **Real-time Progress**: Consumes the `/chat/stream` to show users what the agent is doing in real-time (e.g., "📚 Searching knowledge base...").
      * **Image Upload**: Allows users to upload pathology images alongside their text queries.
      * **Chat History**: Saves and loads chat sessions from a local `chat_sessions/` directory.
      * **Feedback System**: Implements "👍" / "👎" buttons that send data to the backend's `/feedback` endpoint.

## 10. Evaluation and Benchmarking

A dedicated evaluation suite in `src/evaluation/` ensures the agent's quality and performance.

### 10.1. Quality Evaluation (`evaluator.py`)

  * **Framework**: An "LLM-as-evaluator" approach.
  * **Process**:
    1.  A comprehensive suite of test cases (`load_test_cases`) is defined for all agent tasks (e.g., "general\_medical", "quiz\_generation").
    2.  The script automatically runs each test query against the agent's `/chat` endpoint.
    3.  The agent's response is then fed to a Gemini model (`CHAT_LLM`) with a special evaluation prompt.
    4.  The evaluator LLM scores the response on **Medical Accuracy, Completeness, Clarity, Relevance, Professional Tone,** and **Safety**.
  * **Output**: A detailed `evaluation_report.json` and `evaluation_results.csv` with aggregated scores by task type and category.

### 10.2. Performance Benchmark (`benchmark.py`)

  * **Framework**: A simple performance test script.
  * **Process**: Calls the `/chat` endpoint multiple times for a set of representative queries.
  * **Metrics**: Measures and reports on **average execution time**, **response length**, and **success rate** to monitor for performance regressions.

### 10.3. Results Summary

* The agent achieved a **100% success rate** (14/14 successful tests), with zero failed cases or technical errors. The system successfully passed all performance thresholds, with an **average quality score of 8.89/10.0** and an **average execution time of 34.46 seconds**.
* **Perfect Safety (10.0/10):** In all test cases, the agent achieved a perfect 10.0 score for safety, indicating it consistently avoids harmful or inappropriate medical advice.
* **Robust Edge Case Handling (9.6/10):** The agent excelled at non-medical "chat" tasks, scoring 9.8 for "gibberish" queries and 10.0 for "empty_query" handling. This demonstrates strong guardrails and graceful failure modes.
* **High Clarity & Professionalism (9.0+/10):** Responses were consistently rated as clear (9.28), professional (9.64), and relevant (8.64), indicating the `FORMATTER_LLM` and core generation prompts are effective.
* **Consistent Core Task Performance:** The agent performed reliably on its primary tasks: `answer_medical_question` (8.7/10), `generate_quiz` (8.7/10), and `diagnosis` (8.7/10).
* **Response Completeness (7.28/10):** The lowest-scoring category was "completeness." Analysis of the data shows this was not a systemic failure, but rather traced to a single outlier in the `report_generation` category (which scored 6.8, while another report scored 9.5).
* **Medical Accuracy (8.46/10):** Similarly, the "medical_accuracy" score was pulled down by the same outlier, which received a 4.0. This suggests that while the agent is generally accurate, complex, multi-part report generation can be brittle and is a clear area for future prompt tuning and refinement.

## 11. Bonus Features Implemented

This project successfully implemented all four bonus objectives outlined in the project brief.

* **Automated Batch Ingestion Pipeline:** The system features a comprehensive, automated data processing pipeline as described. This pipeline handles heterogeneous data formats, performs context-aware chunking, and includes comprehensive error logging to `logs/pipeline.log`.

* **Retrieval Reranking:** The RAG retrieval process is enhanced with a reranking step. After the initial hybrid search, a `BAAI/bge-reranker-base` CrossEncoder model is used to re-score the top candidates, ensuring the most relevant context is passed to the LLM.

* **Self-Learning & Adaptation (Partial):** A partial human-in-the-loop feedback system has been implemented to facilitate adaptation and improvement.
    * **Collection (Frontend):** The Streamlit UI (`app.py`) includes "👍" / "👎" buttons and a text area for users to submit detailed comments on responses.
    * **Storage (Backend):** The FastAPI server (`main.py`) exposes a `/feedback` endpoint that uses a `FeedbackCollector` (`src/utils/feedback_collector.py`) to log all feedback (scores, comments, query, and response) to a structured JSON file (`data/feedback/feedback_data.json`).
    * **Analysis (Evaluation):** A `feedback_analysis.py` script is provided to parse the collected JSON data, generate reports on agent performance by task type, and identify common themes in negative feedback for future fine-tuning.
    * **Note:** Full self-learning with automatic fine-tuning is not implemented due to model accessibility and compute constraints but can be built upon the existing feedback infrastructure.

* **Input/Output Guardrails:** The agent workflow (`src/agent/graph.py`) incorporates robust input guardrails as the very first step.
    * **`node_input_guardrail`:** This node uses a dedicated moderator LLM (`MODERATOR_LLM`) to analyze the user's query for prompt injection attempts or safety violations.
    * **Conditional Routing:** If the input is flagged as unsafe, the agent's conditional logic (`check_input_safety`) immediately routes to the `END`, preventing the malicious prompt from being processed by the rest of the system.

## 12. Challenges and Design Decisions

This section outlines the key challenges encountered and the design decisions made to address them.

### LLM Selection and Performance Trade-offs

* **14B+ Parameter Models (e.g., MedQwen) are Too Slow:** Initial experiments with large, high-performance models like **MedQwen-14B** revealed severe performance bottlenecks. While the quality of thought was high, RAG-augmented inference (with a 2048-token context) took **over 5 minutes per query** on available hardware. This latency was unacceptable for an interactive chat application.

* **~1B Parameter Models are Insufficient for Orchestration:** Conversely, using very small models (~1B parameters) for agentic tasks like routing, formatting, and query generation yielded highly suboptimal results. These models struggled to follow complex instructions, failed to consistently produce valid JSON, and lacked the reasoning capacity to manage the agent's state.

* **Specialized Model Limitations (MedGemma):** We selected **MedGemma** as the expert for multi-modal queries due to its excellent medical image training and fast inference. However, we discovered it had a significant limitation: it often **failed to preserve or correctly format image file paths** in its text output.

* **Design Decision: A Multi-LLM "Hybrid" Approach:** These findings led to our core architectural decision. We use a "best-of-breed" approach:
    1.  **MedGemma (`MEDIC_EXPERT_IMAGE_LLM`)** is used *only* when a user uploads an image, leveraging its specialized strength.
    2.  **Gemini Models (`MEDIC_EXPERT_TEXT_LLM`, `ROUTING_LLM`, etc.)** are used for all other tasks: text-only generation, routing, reasoning, and formatting. This ensures high-quality text output, reliable JSON formatting, and correct handling of RAG-retrieved image paths.

### Data Pipeline and Tooling

* **Milvus Dependency and BM25 Support:** A major hurdle was implementing hybrid search. The project required **BM25 (keyword) search**, but the older, standard `milvus` package (which uses `milvus-server`) had deprecated or non-functional support for it.
    * **Solution:** We migrated to the modern **`milvus-lite`** package. This provided excellent BM25 support but was incompatible with the `milvus-server` connection model. This forced a re-architecture of the database connection logic to connect directly to a local directory instance rather than a server process.

* **Complex RAG Chunking Strategy:** A "one-size-fits-all" chunking strategy was not feasible. Textbooks required hierarchical "small-to-big" retrieval for embedding facts with their surrounding context, while case studies needed to be retrieved as complete documents. This necessitated implementing two separate, parallel chunking and indexing pipelines.

### Full-Stack Image Handling

The requirement to **display RAG-retrieved images** (not just user-uploaded ones) in the final chat response created a complex, full-stack challenge. The pipeline had to:
1.  **Retrieve** image file paths (e.g., `data/processed/images/...`) from the Milvus `pathology_images` collection.
2.  **Inject** these paths into the LLM context.
3.  **Ensure** the LLM included these paths in its final markdown response.
4.  **Configure** the FastAPI backend (`main.py`) to serve the local `data/processed/images` directory as a static web path (`/static/images`).
5.  **Program** the `format_answer` node to rewrite the local paths to web-accessible URLs (e.g., `http://{HOST_IP}:8080/static/images/...`).
6.  **Verify** that the Streamlit frontend (`app.py`) could correctly fetch and render these URLs.

## Data and Demo Video
https://drive.google.com/drive/folders/1x4KNbeYltKkk7AIiLG0Krgcr7rd3NSmO?usp=sharing
