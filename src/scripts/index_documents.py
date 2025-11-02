import os
import sys
import json
import glob
import logging
import torch
from sklearn.preprocessing import normalize
from pymilvus import (
    connections, utility,
    Collection, CollectionSchema, FieldSchema, DataType,
    Function, FunctionType
)
from sentence_transformers import SentenceTransformer

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)

CHUNKED_DIR = os.path.join(project_root, "data", "chunked")
MILVUS_DB_PATH = os.path.join(project_root, "data", "milvus_db")
EMBEDDING_MODEL = "pritamdeka/S-PubMedBert-MS-MARCO"
EMBEDDING_DIM = 768  # S-PubMedBert-MS-MARCO output dimension

MILVUS_ALIAS = "default"
TEXTBOOK_COLLECTION = "pathology_textbooks"
CASE_STUDY_COLLECTION = "pathology_case_studies"
INSERT_BATCH_SIZE = 128


def connect_to_milvus():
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

def create_milvus_collections():
    """Defines and creates the two Milvus collections."""

    bm25_func = Function(
        name="bm25_func",
        input_field_names=["content"],
        output_field_names=["bm25_embedding"],
        function_type=FunctionType.BM25
    )
    
    # 1. Define Schema for Textbooks
    textbook_fields = [
        FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, is_primary=True, max_length=36),
        FieldSchema(name="source_file", dtype=DataType.VARCHAR, max_length=1024),
        FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=16384, enable_analyzer=True), 
        FieldSchema(name="parent_chunk_1024", dtype=DataType.VARCHAR, max_length=32768), 
        FieldSchema(name="parent_chunk_2048", dtype=DataType.VARCHAR, max_length=65535), 
        FieldSchema(name="content_embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
        FieldSchema(name="bm25_embedding", dtype=DataType.SPARSE_FLOAT_VECTOR)
    ]
    textbook_schema = CollectionSchema(
        textbook_fields, 
        "Pathology textbooks with hybrid search",
        functions=[bm25_func]
    )

    # 2. Define Schema for Case Studies
    case_study_fields = [
        FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, is_primary=True, max_length=36),
        FieldSchema(name="source_file", dtype=DataType.VARCHAR, max_length=1024),
        FieldSchema(name="case_header", dtype=DataType.VARCHAR, max_length=2048),
        FieldSchema(name="content_metadata_json", dtype=DataType.VARCHAR, max_length=8192),
        FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535, enable_analyzer=True), 
        FieldSchema(name="case_block_id", dtype=DataType.VARCHAR, max_length=36), 
        FieldSchema(name="content_embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
        FieldSchema(name="bm25_embedding", dtype=DataType.SPARSE_FLOAT_VECTOR)
    ]
    case_study_schema = CollectionSchema(
        case_study_fields, 
        "Pathology case studies with hybrid search",
        functions=[bm25_func]
    )

    # 3. Create collections if they don't exist
    if not utility.has_collection(TEXTBOOK_COLLECTION, using=MILVUS_ALIAS):
        logger.info(f"Creating collection: {TEXTBOOK_COLLECTION}")
        textbook_collection = Collection(TEXTBOOK_COLLECTION, textbook_schema, using=MILVUS_ALIAS)
        logger.info(f"Collection {TEXTBOOK_COLLECTION} created.")
    else:
        textbook_collection = Collection(TEXTBOOK_COLLECTION, using=MILVUS_ALIAS)

    if not utility.has_collection(CASE_STUDY_COLLECTION, using=MILVUS_ALIAS):
        logger.info(f"Creating collection: {CASE_STUDY_COLLECTION}")
        case_study_collection = Collection(CASE_STUDY_COLLECTION, case_study_schema, using=MILVUS_ALIAS)
        logger.info(f"Collection {CASE_STUDY_COLLECTION} created.")
    else:
        case_study_collection = Collection(CASE_STUDY_COLLECTION, using=MILVUS_ALIAS)

    return (
        textbook_collection, 
        case_study_collection
    )

def load_embedding_model():
    """Loads the BioClinicalBERT model and tokenizer."""
    logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    model = SentenceTransformer(EMBEDDING_MODEL, device=device)
    logger.info("Embedding model loaded successfully.")
    return model

def generate_embeddings(texts, model):
    """Generates embeddings for a batch of texts using SentenceTransformer."""
    embeddings = model.encode(
        texts, 
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True
    )
    
    embeddings = normalize(embeddings, norm='l2', axis=1)
    return embeddings

def main():
    connect_to_milvus()
    textbook_col, case_study_col = create_milvus_collections()
    model = load_embedding_model()

    # Recursively find all chunked JSON files
    chunk_files = glob.glob(os.path.join(CHUNKED_DIR, "**", "*_chunks.json"), recursive=True)
    logger.info(f"Found {len(chunk_files)} chunk files to process.")

    for file_path in chunk_files:
        logger.info(f"Processing chunk file: {file_path}")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            source_type = data.get("source_type")
            source_file = data.get("source_file")
            chunks = data.get("chunks", [])
            
            if not chunks:
                logger.warning(f"No chunks found in {file_path}. Skipping.")
                continue

            if source_type == "textbook":
                collection = textbook_col
            elif source_type == "case-studies":
                collection = case_study_col
            else:
                logger.warning(f"Unknown source_type '{source_type}' in {file_path}. Skipping.")
                continue

            # Insert data in batches
            for i in range(0, len(chunks), INSERT_BATCH_SIZE):
                batch_chunks = chunks[i:i + INSERT_BATCH_SIZE]
                logger.info(f"  Creating batch {i//INSERT_BATCH_SIZE + 1} with {len(batch_chunks)} chunks...")
                
                # Prepare texts for embedding
                texts_to_embed = [chunk['content'] for chunk in batch_chunks]
                
                # Generate embeddings
                embeddings = generate_embeddings(texts_to_embed, model)

                # Prepare data for Milvus insertion
                data_to_insert = []
                if source_type == "textbook":
                    data_to_insert = [
                        [chunk['chunk_id'] for chunk in batch_chunks],
                        [source_file] * len(batch_chunks),
                        [chunk['content'] for chunk in batch_chunks],
                        [chunk['parent_chunk_1024'] for chunk in batch_chunks],
                        [chunk['parent_chunk_2048'] for chunk in batch_chunks],
                        embeddings.tolist(),
                    ]
                elif source_type == "case-studies":
                    data_to_insert = [
                        [chunk['chunk_id'] for chunk in batch_chunks],
                        [source_file] * len(batch_chunks),
                        [chunk.get('case_header', '') for chunk in batch_chunks],
                        [json.dumps(chunk.get('content_metadata', {})) for chunk in batch_chunks],
                        [chunk['content'] for chunk in batch_chunks],
                        [chunk['case_block_id'] for chunk in batch_chunks],
                        embeddings.tolist(),
                    ]
                
                # Insert into Milvus
                collection.insert(data_to_insert)
                
            logger.info(f"Successfully inserted {len(chunks)} chunks for {source_file}.")

        except Exception as e:
            logger.error(f"Failed to process file {file_path}", exc_info=True)

    for col in [textbook_col, case_study_col]:
        col.flush()
        logger.info(f"Collection {col.name} flushed. Current entity count: {col.num_entities}")

    # Create Indexes (After data is flushed)
    for col in [textbook_col, case_study_col]:
        if col.num_entities > 0:
            # Check if an index already exists
            if not col.has_index(index_name="vector_index"):
                logger.info(f"Creating index for collection: {col.name}")
                index_params = {
                    "metric_type": "L2", 
                    "index_type": "AUTOINDEX", 
                    "params": {}
                }
                
                col.create_index(
                    field_name="content_embedding",
                    index_params=index_params,
                    index_name="vector_index"
                )
                logger.info(f"Index created for {col.name}.")
            else:
                logger.info(f"Index 'vector_index' already exists for {col.name}.")
            
            if not col.has_index(index_name="sparse_index"):
                logger.info(f"Creating sparse index (SPARSE_INVERTED_INDEX) for collection: {col.name}")
                sparse_index_params = {
                    "metric_type": "IP",  # Sparse vectors use IP (Inner Product)
                    "index_type": "SPARSE_INVERTED_INDEX",
                    "params": {"drop_ratio_build": 0.1}
                }
                col.create_index(
                    field_name="bm25_embedding",
                    index_params=sparse_index_params,
                    index_name="sparse_index"
                )
                logger.info(f"Sparse index created for {col.name}.")
            else:
                logger.info(f"Sparse index 'sparse_index' already exists for {col.name}.")

            col.load()
            logger.info(f"Collection {col.name} loaded into memory.")
        else:
            logger.info(f"No entities in {col.name}, skipping index and load.")

    logger.info("Milvus ingestion and indexing process finished.")

if __name__ == "__main__":
    main()