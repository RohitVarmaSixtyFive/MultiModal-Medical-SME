import os
import sys
import json
import glob
import logging
import torch
from milvus import default_server
from pymilvus import (
    connections, utility,
    Collection, CollectionSchema, FieldSchema, DataType
)
from transformers import AutoTokenizer, AutoModel

# Add 'src' to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Setup logger
try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)

# --- Configuration ---
CHUNKED_DIR = os.path.join(project_root, "data", "chunked")
EMBEDDING_MODEL = "emilyalsentzer/Bio_ClinicalBERT"
EMBEDDING_DIM = 768  # Bio_ClinicalBERT output dimension

# Milvus Configuration
MILVUS_ALIAS = "default"
TEXTBOOK_COLLECTION = "pathology_textbooks"
CASE_STUDY_COLLECTION = "pathology_case_studies"
INSERT_BATCH_SIZE = 128
# ---------------------

def start_milvus():
    """Starts the milvus-lite server."""
    logger.info("Starting milvus-lite server...")
    try:
        default_server.start()
        logger.info("Milvus-lite server started successfully.")
        connections.connect(alias=MILVUS_ALIAS, host='127.0.0.1',port=default_server.listen_port)
        logger.info("Connected to milvus-lite server.")
    except Exception as e:
        logger.critical(f"Failed to start or connect to milvus-lite: {e}", exc_info=True)
        raise

def create_milvus_collections():
    """Defines and creates the two Milvus collections."""
    
    # 1. Schema for Textbooks (Parent-Child) [cite: 44]
    if not utility.has_collection(TEXTBOOK_COLLECTION, using=MILVUS_ALIAS):
        logger.info(f"Creating collection: {TEXTBOOK_COLLECTION}")
        textbook_fields = [
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, is_primary=True, max_length=36),
            FieldSchema(name="source_file", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=4096),
            FieldSchema(name="parent_chunk_1024", dtype=DataType.VARCHAR, max_length=8192),
            FieldSchema(name="parent_chunk_2048", dtype=DataType.VARCHAR, max_length=16384),
            FieldSchema(name="content_embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM)
        ]
        textbook_schema = CollectionSchema(textbook_fields, "Pathology textbooks with hierarchical chunks")
        Collection(TEXTBOOK_COLLECTION, textbook_schema, using=MILVUS_ALIAS)
        logger.info(f"Collection {TEXTBOOK_COLLECTION} created.")

    # 2. Schema for Case Studies (Metadata-based)
    if not utility.has_collection(CASE_STUDY_COLLECTION, using=MILVUS_ALIAS):
        logger.info(f"Creating collection: {CASE_STUDY_COLLECTION}")
        case_study_fields = [
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, is_primary=True, max_length=36),
            FieldSchema(name="source_file", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=4096),
            FieldSchema(name="metadata_json", dtype=DataType.VARCHAR, max_length=2048), # Store metadata as JSON string
            FieldSchema(name="content_embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM)
        ]
        case_study_schema = CollectionSchema(case_study_fields, "Pathology case studies with header metadata")
        Collection(CASE_STUDY_COLLECTION, case_study_schema, using=MILVUS_ALIAS)
        logger.info(f"Collection {CASE_STUDY_COLLECTION} created.")

    return (
        Collection(TEXTBOOK_COLLECTION, using=MILVUS_ALIAS),
        Collection(CASE_STUDY_COLLECTION, using=MILVUS_ALIAS)
    )

def load_embedding_model():
    """Loads the BioClinicalBERT model and tokenizer."""
    logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    model = AutoModel.from_pretrained(EMBEDDING_MODEL).to(device)
    model.eval() # Set to evaluation mode
    
    logger.info("Embedding model loaded successfully.")
    return tokenizer, model, device

# --- Mean Pooling Function ---
# This is critical for getting a single "sentence embedding" from BERT
def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    return sum_embeddings / sum_mask
# -----------------------------

def generate_embeddings(texts, tokenizer, model, device):
    """Generates embeddings for a batch of texts."""
    with torch.no_grad():
        encoded_input = tokenizer(
            texts, 
            padding=True, 
            truncation=True, 
            max_length=512, # Max input for BERT
            return_tensors='pt'
        ).to(device)
        
        model_output = model(**encoded_input)
        
        sentence_embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
        
        # Normalize embeddings
        sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
        
        return sentence_embeddings.cpu().numpy()

def main():
    start_milvus()
    textbook_col, case_study_col = create_milvus_collections()
    tokenizer, model, device = load_embedding_model()

    # Use glob to recursively find all chunked JSON files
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

            # Select the correct collection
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
                
                # 1. Prepare texts for embedding
                texts_to_embed = [chunk['content'] for chunk in batch_chunks]
                
                # 2. Generate embeddings
                embeddings = generate_embeddings(texts_to_embed, tokenizer, model, device)
                
                # 3. Prepare data for Milvus insertion
                data_to_insert = []
                if source_type == "textbook":
                    data_to_insert = [
                        [chunk['chunk_id'] for chunk in batch_chunks],
                        [source_file] * len(batch_chunks),
                        [chunk['content'] for chunk in batch_chunks],
                        [chunk['parent_chunk_1024'] for chunk in batch_chunks],
                        [chunk['parent_chunk_2048'] for chunk in batch_chunks],
                        embeddings
                    ]
                elif source_type == "case-studies":
                    data_to_insert = [
                        [chunk['chunk_id'] for chunk in batch_chunks],
                        [source_file] * len(batch_chunks),
                        [chunk['content'] for chunk in batch_chunks],
                        [json.dumps(chunk.get('metadata', {})) for chunk in batch_chunks],
                        embeddings
                    ]
                
                # 4. Insert into Milvus
                collection.insert(data_to_insert)
                
            logger.info(f"Successfully inserted {len(chunks)} chunks for {source_file}.")

        except Exception as e:
            logger.error(f"Failed to process file {file_path}", exc_info=True)

    # --- Create Indexes (After all data is inserted) ---
    for col in [textbook_col, case_study_col]:
        if col.num_entities > 0:
            logger.info(f"Creating index for collection: {col.name}")
            col.flush() # Flush data to disk
            
            index_params = {
                "metric_type": "L2", # or "IP" (Inner Product) - L2 is common
                "index_type": "HNSW", # A fast and accurate index
                "params": {"M": 16, "efConstruction": 256}
            }
            
            col.create_index(
                field_name="content_embedding",
                index_params=index_params,
                index_name="vector_index"
            )
            col.load()
            logger.info(f"Index created and collection {col.name} loaded into memory.")

    logger.info("Milvus indexing process finished.")
    
    # Optional: Stop the server if this is the end of the script
    # server.stop()
    # logger.info("Milvus-lite server stopped.")

if __name__ == "__main__":
    main()