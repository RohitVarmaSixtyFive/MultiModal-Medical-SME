import os
import sys
import json
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Literal

from pymilvus import connections, Collection, utility
from sentence_transformers import SentenceTransformer, CrossEncoder
import torch

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)

DOCSTORE_PATH = os.path.join(project_root, "data", "docstore", "case_studies.json")
EMBEDDER_MODEL = "pritamdeka/S-PubMedBert-MS-MARCO"
RERANKER_MODEL = "BAAI/bge-reranker-base"

MILVUS_ALIAS = "default"
TEXTBOOK_COLLECTION = "pathology_textbooks"
CASE_STUDY_COLLECTION = "pathology_case_studies"

RETRIEVAL_TOP_K = 20 
RERANKER_TOP_N = 5   

@dataclass
class ContextItem:
    """A structured class for the final retrieved context."""
    source_file: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    rerank_score: float = 0.0


class RAGRetriever:
    """
    Handles the full Retrieve-and-Rerank pipeline, connecting to Milvus.
    """
    def __init__(self):
        logger.info("Initializing RAGRetriever...")
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

        # Connect to Milvus Server
        self.connect_to_milvus()
        self.textbook_col = Collection(TEXTBOOK_COLLECTION)
        self.case_study_col = Collection(CASE_STUDY_COLLECTION)
        
        logger.info(f"Loading embedder model: {EMBEDDER_MODEL}")
        self.embedder = SentenceTransformer(EMBEDDER_MODEL, device=self.device)
        
        logger.info(f"Loading reranker model: {RERANKER_MODEL}")
        self.reranker = CrossEncoder(RERANKER_MODEL, device=self.device)
        
        logger.info(f"Loading Docstore from {DOCSTORE_PATH}")
        try:
            with open(DOCSTORE_PATH, 'r', encoding='utf-8') as f:
                self.docstore = json.load(f)
            logger.info(f"Loaded Docstore with {len(self.docstore)} entries.")
        except FileNotFoundError:
            logger.warning(f"Docstore not found at {DOCSTORE_PATH}! Case study retrieval will fail.")
            self.docstore = {}
        
        # Load collections into memory (assuming they exist)
        try:
            logger.info("Loading Milvus collections into memory...")
            if utility.has_collection(TEXTBOOK_COLLECTION):
                self.textbook_col.load()
                logger.info(f"{TEXTBOOK_COLLECTION} loaded.")
            else:
                 logger.warning(f"Collection {TEXTBOOK_COLLECTION} not found on server.")

            if utility.has_collection(CASE_STUDY_COLLECTION):
                self.case_study_col.load()
                logger.info(f"{CASE_STUDY_COLLECTION} loaded.")
            else:
                 logger.warning(f"Collection {CASE_STUDY_COLLECTION} not found on server.")
                 
            logger.info("Retriever initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to load collections: {e}", exc_info=True)
            raise

    def connect_to_milvus(self):
        """Connects to an external Milvus server."""
        logger.info(f"Connecting to Milvus server at 127.0.0.1:19530...")
        try:
            connections.connect(
                alias=MILVUS_ALIAS, 
                host='127.0.0.1', 
                port='19530'
            )
            server_version = utility.get_server_version()
            logger.info(f"Connected to Milvus server version: {server_version}")
        except Exception as e:
            logger.critical(f"Failed to connect to Milvus at 127.0.0.1:19530: {e}", exc_info=True)
            raise

    def embed_query(self, query: str) -> List[float]:
        """Embeds a single query string."""
        embedding = self.embedder.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embedding.tolist()

    def search_collections(
        self,
        query_vector: List[float],
        collections_to_search: Literal["both", "textbooks", "case_studies"] = "both"
    ) -> List[Any]:
        """Searches specified collections and returns a combined list of candidates."""
        
        textbook_fields = ["source_file", "content", "parent_chunk_2048"]
        case_study_fields = ["source_file", "content", "case_block_id", "case_header", "content_metadata_json"]
        
        search_params = {
            "metric_type": "L2",
            "params": {"ef": 256},
        }

        all_results = []

        if collections_to_search in ["both", "textbooks"]:
            try:
                k = RETRIEVAL_TOP_K if collections_to_search == "textbooks" else RETRIEVAL_TOP_K // 2
                logger.info(f"Searching {TEXTBOOK_COLLECTION} for top {k}...")
                tb_results = self.textbook_col.search(
                    data=[query_vector],
                    anns_field="content_embedding",
                    param=search_params,
                    limit=k,
                    output_fields=textbook_fields
                )[0]
                for hit in tb_results:
                    hit.collection_name = TEXTBOOK_COLLECTION
                    all_results.append(hit)
            except Exception as e:
                logger.error(f"Error searching {TEXTBOOK_COLLECTION}: {e}", exc_info=True)

        if collections_to_search in ["both", "case_studies"]:
            try:
                k = RETRIEVAL_TOP_K if collections_to_search == "case_studies" else RETRIEVAL_TOP_K // 2
                logger.info(f"Searching {CASE_STUDY_COLLECTION} for top {k}...")
                cs_results = self.case_study_col.search(
                    data=[query_vector],
                    anns_field="content_embedding",
                    param=search_params,
                    limit=k,
                    output_fields=case_study_fields
                )[0]
                for hit in cs_results:
                    hit.collection_name = CASE_STUDY_COLLECTION
                    all_results.append(hit)
            except Exception as e:
                logger.error(f"Error searching {CASE_STUDY_COLLECTION}: {e}", exc_info=True)
            
        logger.info(f"Found {len(all_results)} total initial candidates.")
        return all_results

    def rerank_results(self, query: str, results: List[Any]) -> List[Any]:
        """Reranks the combined results using the CrossEncoder."""
        if not results:
            return []
            
        logger.info(f"Reranking {len(results)} candidates with BGE-Reranker...")
        
        pairs = [(query, hit.entity.get('content', '')) for hit in results if hit.entity.get('content')]
        
        if not pairs:
            logger.warning("No valid (query, content) pairs found for reranking.")
            return []

        scores = self.reranker.predict(pairs, show_progress_bar=False)
        
        # Add scores back to the original hits
        # Ensure we only consider hits that had valid content
        valid_hits = [hit for hit in results if hit.entity.get('content')]
        for i, hit in enumerate(valid_hits):
             hit.rerank_score = scores[i]
             
        # Sort the valid hits by the new score
        valid_hits.sort(key=lambda x: x.rerank_score, reverse=True)
        
        # Return the top N hits
        reranked_hits = valid_hits[:RERANKER_TOP_N]
            
        logger.info(f"Reranked to top {len(reranked_hits)} results.")
        return reranked_hits

    def fetch_full_context(self, reranked_hits: List[Any]) -> List[ContextItem]:
        """Fetches the full parent context for the final results."""
        final_context_list = []
        
        for hit in reranked_hits:
            source_file = hit.entity.get('source_file')
            retrieved_chunk = hit.entity.get('content')
            score = float(hit.rerank_score)
            
            if hit.collection_name == TEXTBOOK_COLLECTION:
                full_content = hit.entity.get('parent_chunk_2048')
                if full_content:
                    final_context_list.append(ContextItem(
                        source_file=source_file,
                        content=full_content,
                        metadata={"type": "textbook", "retrieved_chunk": retrieved_chunk},
                        rerank_score=score
                    ))
            
            elif hit.collection_name == CASE_STUDY_COLLECTION:
                case_block_id = hit.entity.get('case_block_id')
                full_content = self.docstore.get(case_block_id)
                
                if not full_content:
                    logger.warning(f"Could not find case_block_id {case_block_id} in Docstore for source {source_file}.")
                    continue
                    
                metadata_json_str = hit.entity.get('content_metadata_json', '{}')
                try:
                    chunk_meta = json.loads(metadata_json_str)
                except json.JSONDecodeError:
                    chunk_meta = {}
                    
                final_context_list.append(ContextItem(
                    source_file=source_file,
                    content=full_content,
                    metadata={
                        "type": "case-study",
                        "case_header": hit.entity.get('case_header'),
                        "chunk_metadata": chunk_meta,
                        "retrieved_chunk": retrieved_chunk
                    },
                    rerank_score=score
                ))
                
        return final_context_list

    def retrieve(
        self,
        query: str,
        collections_to_search: Literal["both", "textbooks", "case_studies"] = "both"
    ) -> List[ContextItem]:
        """
        The main public method to perform the full RAG pipeline.
        
        Args:
            query: The user's query string.
            collections_to_search: Which collection(s) to search ('both', 'textbooks', 'case_studies').
        
        Returns:
            A list of ContextItem objects containing the final, reranked, full context.
        """
        logger.info(f"RAG Pipeline Started for query: '{query[:50]}...'")
        logger.info(f"Searching collections: {collections_to_search}")
        
        # Embed query
        query_vector = self.embed_query(query)
        
        # Search specified collections
        initial_results = self.search_collections(query_vector, collections_to_search)
        
        # Rerank results
        reranked_hits = self.rerank_results(query, initial_results)

        # Fetch full parent context
        final_context = self.fetch_full_context(reranked_hits)
        
        logger.info(f"RAG Pipeline Finished. Returning {len(final_context)} contexts.")
        return final_context


if __name__ == "__main__":
    import time
    retriever = RAGRetriever()
    
    query1 = "What is the diagnosis for a patient with fever and ring-form trophozoites in blood smear?"
    query2 = "Treatment options for bacterial meningitis"
    query3 = "Case study involving sepsis"

    # Test Case 1: Search Both
    print("\nTesting Search: Both Collections")
    start_time = time.time()
    results_both = retriever.retrieve(query1, collections_to_search="both")
    end_time = time.time()
    print(f"Query completed in {end_time - start_time:.2f} seconds.")
    print(f"Found {len(results_both)} contexts.")
    with open("sample_retrieved_context_1.txt", "w", encoding="utf-8") as f:
        for i, item in enumerate(results_both): 
            f.write(f"Source File: {item.source_file}\n")
            f.write(f"Rerank Score: {item.rerank_score}\n")
            f.write("Content:\n")
            f.write(item.content)
            f.write("\n" + "="*80 + "\n")

    # Test Case 2: Search Textbooks Only
    print("\nTesting Search: Textbooks Only")
    start_time = time.time()
    results_tb = retriever.retrieve(query2, collections_to_search="textbooks")
    end_time = time.time()
    print(f"Query completed in {end_time - start_time:.2f} seconds.")
    print(f"Found {len(results_tb)} contexts.")
    with open("sample_retrieved_context_2.txt", "w", encoding="utf-8") as f:
        for i, item in enumerate(results_tb): 
            f.write(f"Source File: {item.source_file}\n")
            f.write(f"Rerank Score: {item.rerank_score}\n")
            f.write("Content:\n")
            f.write(item.content)
            f.write("\n" + "="*80 + "\n")

    # Test Case 3: Search Case Studies Only
    print("\nTesting Search: Case Studies Only")
    start_time = time.time()
    results_cs = retriever.retrieve(query3, collections_to_search="case_studies")
    end_time = time.time()
    print(f"Query completed in {end_time - start_time:.2f} seconds.")
    print(f"Found {len(results_cs)} contexts.")
    with open("sample_retrieved_context_3.txt", "w", encoding="utf-8") as f:
        for i, item in enumerate(results_cs): 
            f.write(f"Source File: {item.source_file}\n")
            f.write(f"Rerank Score: {item.rerank_score}\n")
            f.write("Content:\n")
            f.write(item.content)
            f.write("\n" + "="*80 + "\n")

    print("\nExample usage finished.")