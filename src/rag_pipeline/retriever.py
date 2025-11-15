import os
import sys
import json
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Literal

from pymilvus import connections, Collection, utility
from sentence_transformers import SentenceTransformer, CrossEncoder
import torch
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from typing import List, Dict, Any, Literal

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
MILVUS_DB_PATH = os.path.join(project_root, "data", "milvus_db")

EMBEDDER_MODEL = "pritamdeka/S-PubMedBert-MS-MARCO"
RERANKER_MODEL = "BAAI/bge-reranker-base"

MILVUS_ALIAS = "default"
TEXTBOOK_COLLECTION = "pathology_textbooks"
CASE_STUDY_COLLECTION = "pathology_case_studies"
IMAGE_COLLECTION = "pathology_images"

RETRIEVAL_TOP_K = 20 
RERANKER_TOP_N = 5   
IMAGE_RETRIEVAL_TOP_K = 5

@dataclass
class ContextItem:
    """A structured class for the final retrieved context."""
    source_file: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    rerank_score: float = 0.0

@dataclass
class ImageContextItem:
    """A structured class for the final retrieved image context."""
    image_path: str
    caption: str
    rerank_score: float

class RAGRetriever:
    """
    Handles Retrieve-and-Rerank for text and simple retrieval for images.
    """
    def __init__(self):
        logger.info("Initializing RAGRetriever...")
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

        self.connect_to_milvus()
        
        # Load Models
        logger.info(f"Loading embedder model: {EMBEDDER_MODEL}")
        self.embedder = SentenceTransformer(EMBEDDER_MODEL, device=self.device)
        
        logger.info(f"Loading reranker model: {RERANKER_MODEL}")
        self.reranker = CrossEncoder(RERANKER_MODEL, device=self.device)
        
        # Load Docstore
        logger.info(f"Loading Docstore from {DOCSTORE_PATH}")
        try:
            with open(DOCSTORE_PATH, 'r', encoding='utf-8') as f:
                self.docstore = json.load(f)
            logger.info(f"Loaded Docstore with {len(self.docstore)} entries.")
        except FileNotFoundError:
            logger.warning(f"Docstore not found at {DOCSTORE_PATH}! Case study retrieval will fail.")
            self.docstore = {}
        
        # Load collections into memory
        try:
            logger.info("Loading Milvus collections into memory...")
            self.textbook_col = self.load_collection(TEXTBOOK_COLLECTION)
            self.case_study_col = self.load_collection(CASE_STUDY_COLLECTION)
            self.image_col = self.load_collection(IMAGE_COLLECTION)
                 
            logger.info("Retriever initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to load collections: {e}", exc_info=True)
            raise

    def load_collection(self, collection_name: str) -> Collection:
        """Helper to check, get, and load a collection."""
        if not utility.has_collection(collection_name):
             logger.warning(f"Collection {collection_name} not found on server. Searches will fail.")
             raise Exception(f"Missing required collection: {collection_name}")
        
        collection = Collection(collection_name)
        collection.load()
        logger.info(f"Collection {collection_name} loaded.")
        return collection
    

    def connect_to_milvus(self):
        os.makedirs(MILVUS_DB_PATH, exist_ok=True)
        db_path = os.path.join(MILVUS_DB_PATH, "milvus.db")

        logger.info(f"Using Milvus Lite. Connecting to database file at: {db_path}")
        try:
            connections.connect(
                alias=MILVUS_ALIAS, 
                uri=db_path
            )
            logger.info("Connected to Milvus Lite successfully.")
        except Exception as e:
            logger.critical(f"Failed to connect to Milvus Lite: {e}", exc_info=True)
            sys.exit(1)

    def embed_query(self, query: str) -> List[float]:
        """Embeds a single query string."""
        embedding = self.embedder.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return embedding.tolist()

    def search_collections(
        self,
        query: str,
        query_vector: List[float],
        collections_to_search: Literal["both", "textbooks", "case_studies"] = "both"
    ) -> List[Any]:
        """Searches specified collections and returns a combined list of candidates."""
        
        textbook_fields = ["source_file", "content", "parent_chunk_2048"]
        case_study_fields = ["source_file", "content", "case_block_id", "case_header", "content_metadata_json"]
        
        dense_search_params = {
            "metric_type": "L2", 
            "params": {"ef": 256}, 
        }
        sparse_search_params = {
            "metric_type": "IP", # BM25 uses IP
            "params": {"drop_ratio_search": 0.1}
        }

        all_hits = {}

        logger.info("Performing Dense (Semantic) Search")
        if collections_to_search in ["both", "textbooks"]:
            try:
                k = RETRIEVAL_TOP_K if collections_to_search == "textbooks" else RETRIEVAL_TOP_K // 2
                tb_results = self.textbook_col.search(
                    data=[query_vector],
                    anns_field="content_embedding",
                    param=dense_search_params,
                    limit=k,
                    output_fields=textbook_fields
                )[0]
                for hit in tb_results:
                    hit.collection_name = TEXTBOOK_COLLECTION
                    all_hits[hit.id] = hit
            except Exception as e:
                logger.error(f"Error in dense search on {TEXTBOOK_COLLECTION}: {e}", exc_info=True)

        if collections_to_search in ["both", "case_studies"]:
            try:
                k = RETRIEVAL_TOP_K if collections_to_search == "case_studies" else RETRIEVAL_TOP_K // 2
                cs_results = self.case_study_col.search(
                    data=[query_vector],
                    anns_field="content_embedding",
                    param=dense_search_params,
                    limit=k,
                    output_fields=case_study_fields
                )[0]
                for hit in cs_results:
                    hit.collection_name = CASE_STUDY_COLLECTION
                    all_hits[hit.id] = hit
            except Exception as e:
                logger.error(f"Error in dense search on {CASE_STUDY_COLLECTION}: {e}", exc_info=True)

        logger.info("Performing Sparse (Keyword) Search")
        if collections_to_search in ["both", "textbooks"]:
            try:
                k = RETRIEVAL_TOP_K if collections_to_search == "textbooks" else RETRIEVAL_TOP_K // 2
                # For BM25, the 'data' is the raw query string
                tb_results_sparse = self.textbook_col.search(
                    data=[query],
                    anns_field="bm25_embedding",
                    param=sparse_search_params,
                    limit=k,
                    output_fields=textbook_fields
                )[0]
                for hit in tb_results_sparse:
                    hit.collection_name = TEXTBOOK_COLLECTION
                    all_hits[hit.id] = hit 
            except Exception as e:
                logger.error(f"Error in sparse search on {TEXTBOOK_COLLECTION}: {e}", exc_info=True)

        if collections_to_search in ["both", "case_studies"]:
            try:
                k = RETRIEVAL_TOP_K if collections_to_search == "case_studies" else RETRIEVAL_TOP_K // 2
                cs_results_sparse = self.case_study_col.search(
                    data=[query],
                    anns_field="bm25_embedding",
                    param=sparse_search_params,
                    limit=k,
                    output_fields=case_study_fields
                )[0]
                for hit in cs_results_sparse:
                    hit.collection_name = CASE_STUDY_COLLECTION
                    all_hits[hit.id] = hit 
            except Exception as e:
                logger.error(f"Error in sparse search on {CASE_STUDY_COLLECTION}: {e}", exc_info=True)
        
        combined_results = list(all_hits.values())
        logger.info(f"Found {len(combined_results)} total unique candidates from hybrid search.")
        return combined_results

    def rerank_results(self, query: str, results: List[Any]) -> List[Any]:
        """Reranks the combined results using the CrossEncoder."""
        if not results:
            return []
            
        # logger.info(f"Reranking {len(results)} candidates with BGE-Reranker...")
        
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
        # logger.info(f"RAG Pipeline Started")
        # logger.info(f"Searching collections: {collections_to_search}")
        
        # Embed query
        query_vector = self.embed_query(query)
        
        # Search specified collections
        initial_results = self.search_collections(query, query_vector, collections_to_search)
        
        # Rerank results
        reranked_hits = self.rerank_results(query, initial_results)

        # Fetch full parent context
        final_context = self.fetch_full_context(reranked_hits)
        
        # logger.info(f"RAG Pipeline Finished. Returning {len(final_context)} contexts.")
        logger.info(f"Returning {len(final_context)} contexts. Total tokens = {sum(len(item.content.split()) for item in final_context)}")
        return final_context
    
    def retrieve_images(self, query: str) -> List[ImageContextItem]:
        """
        Retrieves relevant images based on a query.
        Returns:
            A list of ImageContextItem objects.
        """
        logger.info(f"Image RAG Started for query: '{query[:50]}...'")
        
        # Embed query
        query_vector = self.embed_query(query)
        
        dense_search_params = {
            "metric_type": "L2",
            "params": {"ef": 256},
        }
        sparse_search_params = {
            "metric_type": "IP",
            "params": {"drop_ratio_search": 0.1}
        }
        image_fields = ["image_path", "caption_text"]

        all_hits = {}
        
        # Perform Dense Search
        try:
            results_dense = self.image_col.search(
                data=[query_vector],
                anns_field="caption_embedding",
                param=dense_search_params,
                limit=IMAGE_RETRIEVAL_TOP_K,
                output_fields=image_fields
            )[0]
            for hit in results_dense:
                all_hits[hit.id] = hit
        except Exception as e:
            logger.error(f"Error in dense search on {IMAGE_COLLECTION}: {e}", exc_info=True)
        
        # Perform Sparse (BM25) Search
        try:
            results_sparse = self.image_col.search(
                data=[query],
                anns_field="bm25_embedding", 
                param=sparse_search_params,
                limit=IMAGE_RETRIEVAL_TOP_K,
                output_fields=image_fields
            )[0]
            for hit in results_sparse:
                all_hits[hit.id] = hit
        except Exception as e:
            logger.error(f"Error in sparse search on {IMAGE_COLLECTION}: {e}", exc_info=True)

        # Rerank the combined, de-duplicated results
        combined_candidates = list(all_hits.values())
        if not combined_candidates:
            logger.warning("No image candidates found from hybrid search.")
            return []
            
        logger.info(f"Reranking {len(combined_candidates)} image candidates...")
        pairs = [(query, hit.entity.get('caption_text', '')) for hit in combined_candidates]
        
        if not pairs:
            logger.warning("No valid (query, caption) pairs found for image reranking.")
            return []
            
        scores = self.reranker.predict(pairs, show_progress_bar=False)
        
        combined_with_scores = list(zip(scores, combined_candidates))
        combined_with_scores.sort(key=lambda x: x[0], reverse=True) 
        
        final_reranked_hits = [hit for score, hit in combined_with_scores[:IMAGE_RETRIEVAL_TOP_K]]
        
        final_images = []
        for i, hit in enumerate(final_reranked_hits):
            final_images.append(ImageContextItem(
                image_path=hit.entity.get('image_path'),
                caption=hit.entity.get('caption_text'),
                rerank_score=float(combined_with_scores[i][0]) 
            ))
            
        logger.info(f"Image RAG Finished. Returning {len(final_images)} images.")
        # logger.info(f"Image Paths: {[item.image_path for item in final_images]}")
        return final_images
    
    def as_langchain_retriever(
        self, 
        collections_to_search: Literal["both", "textbooks", "case_studies"] = "both"
    ) -> BaseRetriever:
        """
        Creates a LangChain-compatible retriever instance from this class.
        """
        # We create a new "inner class" that IS a BaseRetriever
        # and has access to the parent RAGRetriever's methods.
        
        class LangChainRetrieverWrapper(BaseRetriever):
            parent_retriever: "RAGRetriever" = self
            collections: str = collections_to_search

            def _get_relevant_documents(
                self, 
                query: str, 
                *, 
                run_manager: CallbackManagerForRetrieverRun, 
                **kwargs
            ) -> List[Document]:
                """
                LangChain's standard retrieval method.
                It performs the full retrieve-and-rerank pipeline.
                """
                logger.info(f"LangChainRetrieverWrapper called with query: {query}")
                
                # Use the parent's full retrieve method
                context_items = self.parent_retriever.retrieve(
                    query, 
                    collections_to_search=self.collections
                )
                
                # Convert our ContextItem objects to LangChain Document objects
                documents = []
                for item in context_items:
                    doc = Document(
                        page_content=item.content,
                        metadata={
                            "source_file": item.source_file,
                            "rerank_score": item.rerank_score,
                            **item.metadata # Add 'type', 'retrieved_chunk', etc.
                        }
                    )
                    documents.append(doc)
                return documents

        return LangChainRetrieverWrapper()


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

    # Test Case 4: Image retrieval
    print("\nTesting Search: Images")
    image_query = "brain tumor MRI scan"
    start_time = time.time()
    results_images = retriever.retrieve_images(image_query)
    end_time = time.time()
    print(f"Query completed in {end_time - start_time:.2f} seconds.")
    print(f"Found {len(results_images)} images:")
    with open("sample_retrieved_images.txt", "w", encoding="utf-8") as f:
        for i, item in enumerate(results_images): 
            f.write(f"Image Path: {item.image_path}\n")
            f.write(f"Caption: {item.caption}\n")
            f.write(f"Score (L2 Distance): {item.rerank_score}\n")
            f.write("\n" + "="*80 + "\n")

    print("\nExample usage finished.")
