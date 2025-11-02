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
* **ScienceDirect "IDCases" Journal Articles (approx. 2000 PDFs)**: A large volume of individual case reports downloaded from the ScienceDirect journal "IDCases". These provide a diverse set of recent, specific examples. Image extraction was not required.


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


## 4. Vector Embedding and Indexing

This stage converts the textual chunks into numerical vectors and stores them, along with their associated metadata, in a specialized vector database optimized for similarity search.

### 4.1. Embedding Model

* **Model:** `pritamdeka/S-PubMedBert-MS-MARCO`
* **Rationale:** This model was selected as a significant improvement over using a base BERT model (like BioClinicalBERT) with simple mean pooling. It is a Sentence Transformer, meaning it was explicitly fine-tuned on sentence pair tasks (using PubMed abstracts and MS MARCO data) to produce embeddings where semantic similarity corresponds to vector proximity. This is ideal for RAG retrieval. Its domain-specific training on PubMed aligns well with the project's medical focus.

### 4.2. Vector Database: Milvus

* **Choice:** Milvus was chosen as it is a project requirement, a popular open-source vector database, and offers robust performance and scalability.
* **Deployment:** The system is configured to connect to a Milvus instance managed externally via the `milvus-server` command-line tool, persisting data within the project structure at `data/milvus_db/`. This ensures project portability and avoids reliance on hidden system directories.
* **Client:** The `pymilvus` Python SDK (lower-level API) is used for interaction. This choice provides explicit control over schema definition, which is necessary for managing the two distinct collection structures required by the different chunking strategies.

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
    * **Indexing:** An HNSW index (`vector_index`) is built on the `content_embedding` field using the L2 distance metric. HNSW provides a good balance of search speed and accuracy.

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
    * **Indexing:** An HNSW index (`vector_index`) is built on the `content_embedding` field using the L2 distance metric.

## 5. RAG Retrieval Pipeline

The `RAGRetriever` class encapsulates the logic for querying the indexed data, refining results, and preparing context suitable for feeding into a large language model (LLM).

### 5.1. Retrieval

* **Query Embedding:** The input user query is first embedded using the same `S-PubMedBert-MS-MARCO` model and L2 normalization applied during indexing.
* **Milvus Search:** The search collections method performs a vector similarity search against the specified Milvus collections (`textbooks`, `case_studies`, or `both`). It retrieves an initial set of `RETRIEVAL_TOP_K = 20` candidates based on L2 distance from the query vector. The search requests relevant metadata fields necessary for subsequent steps.

### 5.2. Reranking

* **Rationale:** Initial vector similarity search (retrieval) prioritizes semantic closeness based on the embedding space but may not perfectly capture the nuanced relevance to the specific query. Reranking adds a second, more computationally intensive step to refine the order based on direct query-document comparison.
* **Model:** `BAAI/bge-reranker-base`, a CrossEncoder model.
* **Implementation:** The rerank results method takes the Top-K candidates from Milvus. It constructs pairs of `(query, candidate_content)` which are passed to the `bge-reranker` model, which outputs a relevance score for each pair. The candidates are then re-sorted based on these scores, and the final `RERANKER_TOP_N = 5` results are selected.

### 5.3. Context Assembly

* **Textbook Context:** For results originating from the `pathology_textbooks` collection, the full text stored in the `parent_chunk_2048` field is used as the final context.
* **Case Study Context:** For results from the `pathology_case_studies` collection, the `case_block_id` is extracted. This ID is used as a key to look up the corresponding full case report text from the in-memory Docstore. This retrieved full text serves as the final context.



## 6. Current Project Status and Next Steps

The foundational data pipeline and the core RAG retrieval mechanism are now complete and functional. The system successfully ingests diverse document types, applies tailored, content-aware chunking strategies, indexes data using a domain-specific embedding model in Milvus, and implements a retrieve-and-rerank strategy with full context assembly using a Docstore pattern.


**Remaining Work:**
1.  Integrate the `RAGRetriever` output with an LLM to implement the expert Q&A functionality. Develop logic for generating quizzes or summaries based on retrieved context.
2.  Package the Q&A, quiz generation, and potentially report generation (including exporting to PDF/DOCX) functionalities as distinct tools with well-defined inputs and outputs. Implement the required Email Automation tool.
3.  Design and implement the agent logic that can understand user requests, plan sequences of tool calls, manage context/memory, and execute the plan to fulfill complex tasks (like "research topic X and email me a summary report").
4.  Build the main API server to provide an interface for interacting with the agent. Define API endpoints, request/response schemas, and potentially handle user sessions/history.


## Problems
- Milvus deprecated version does not support BM25. milvus package is outdated and using milvus-server code, BM25 did not work. Had to use the updated milvus-lite package which no longer supports the milvus-server code. needed changes in the code to connect from server to local dir
- MedQwen 14B thinking model was 9.5tokens/sec and with rag (2048 tokens) it took more than 5 mins for inference

```
graph TD
    A[User Query (Text or Text+Image)] --> B{1. Gemini API (Orchestrator)};
    B -- classifies as 'conversational' --> C[Generate Chat Response];
    B -- classifies as 'expert_text_query' --> D{2. RAG Retriever};
    B -- classifies as 'expert_image_query' --> D;

    D -- retrieve("textbooks", "case_studies") --> E[Get Text Context from Milvus];

    subgraph "Expert Answering"
        E -- pass context --> F{3a. MedQwen-14B (Local)};
        E -- pass context & image --> G{3b. MedGemma-4B (Local)};
    end

    D -- route based on classification --> F;
    D -- route based on classification --> G;

    F -- generates final answer --> H[Format & Return Response];
    G -- generates final answer --> H;
    C --> H;
```