import os
import sys
import json
import logging
import torch
from sklearn.preprocessing import normalize
from pymilvus import (
    connections, utility,
    Collection, CollectionSchema, FieldSchema, DataType,
    Function, FunctionType
)
from sentence_transformers import SentenceTransformer
import uuid

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)

IMAGE_METADATA_PATH = os.path.join(project_root, "data", "processed", "images", "image_metadata.json")
MILVUS_DB_PATH = os.path.join(project_root, "data", "milvus_db")
EMBEDDING_MODEL = "pritamdeka/S-PubMedBert-MS-MARCO"
EMBEDDING_DIM = 768

MILVUS_ALIAS = "default"
IMAGE_COLLECTION = "pathology_images"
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

def create_image_collection():
    """Defines and creates the new image collection in Milvus."""
    
    bm25_func = Function(
        name="bm25_img_func",
        input_field_names=["caption_text"],
        output_field_names=["bm25_embedding"],
        function_type=FunctionType.BM25
    )

    if not utility.has_collection(IMAGE_COLLECTION, using=MILVUS_ALIAS):
        logger.info(f"Creating collection: {IMAGE_COLLECTION}")
        image_fields = [
            FieldSchema(name="image_id", dtype=DataType.VARCHAR, is_primary=True, max_length=36),
            FieldSchema(name="image_path", dtype=DataType.VARCHAR, max_length=1024),
            FieldSchema(name="caption_text", dtype=DataType.VARCHAR, max_length=16384, enable_analyzer=True), 
            FieldSchema(name="caption_embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
            FieldSchema(name="bm25_embedding", dtype=DataType.SPARSE_FLOAT_VECTOR)
        ]
        image_schema = CollectionSchema(image_fields, "Pathology images and their captions", functions=[bm25_func])
        collection = Collection(IMAGE_COLLECTION, image_schema, using=MILVUS_ALIAS)
        logger.info(f"Collection {IMAGE_COLLECTION} created.")
    else:
        logger.info(f"Collection {IMAGE_COLLECTION} already exists.")
        collection = Collection(IMAGE_COLLECTION, using=MILVUS_ALIAS)

    return collection

def load_embedding_model():
    """Loads the SentenceTransformer model."""
    logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    model = SentenceTransformer(EMBEDDING_MODEL, device=device)
    logger.info("Embedding model loaded successfully.")
    return model

def generate_embeddings(texts, model):
    """Generates embeddings for a batch of texts."""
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
    image_col = create_image_collection()
    model = load_embedding_model()

    # Load the image metadata JSON
    logger.info(f"Loading image metadata from: {IMAGE_METADATA_PATH}")
    try:
        with open(IMAGE_METADATA_PATH, 'r', encoding='utf-8') as f:
            image_data = json.load(f)
    except FileNotFoundError:
        logger.error(f"Image metadata file not found at {IMAGE_METADATA_PATH}. Exiting.")
        return
    except json.JSONDecodeError:
        logger.error(f"Failed to decode JSON from {IMAGE_METADATA_PATH}. Exiting.")
        return
        
    logger.info(f"Found {len(image_data)} images to process.")

    # Filter out entries with no caption
    images_to_index = [item for item in image_data if item.get("markdown_caption")]
    logger.info(f"Found {len(images_to_index)} images with valid captions to index.")

    # Insert data in batches
    for i in range(0, len(images_to_index), INSERT_BATCH_SIZE):
        batch_items = images_to_index[i:i + INSERT_BATCH_SIZE]
        logger.info(f"  Creating batch {i//INSERT_BATCH_SIZE + 1} with {len(batch_items)} images...")
        
        # Prepare captions for embedding
        captions_to_embed = [item['markdown_caption'] for item in batch_items]
        
        # Generate embeddings
        embeddings = generate_embeddings(captions_to_embed, model)
        
        # Prepare data for Milvus insertion
        data_to_insert = [
            [str(uuid.uuid4()) for _ in batch_items], # image_id
            [item['saved_image_path'] for item in batch_items], # image_path
            captions_to_embed, # caption_text
            embeddings # caption_embedding
        ]
        
        # Insert into Milvus
        image_col.insert(data_to_insert)
        
    logger.info(f"Successfully inserted {len(images_to_index)} image captions.")

    # Flush and create index
    image_col.flush()
    logger.info(f"Collection {image_col.name} flushed. Current entity count: {image_col.num_entities}")

    if not image_col.has_index(index_name="image_caption_index"):
        logger.info(f"Creating dense index (HNSW) for: {image_col.name}")
        dense_index_params = {
            "metric_type": "L2", 
            "index_type": "AUTOINDEX", 
            "params": {}
        }
        image_col.create_index(
            field_name="caption_embedding",
            index_params=dense_index_params,
            index_name="image_caption_index"
        )
        logger.info(f"Dense index created for {image_col.name}.")
    else:
        logger.info(f"Dense index 'image_caption_index' already exists for {image_col.name}.")

    if not image_col.has_index(index_name="image_sparse_index"):
        logger.info(f"Creating sparse index (SPARSE_INVERTED_INDEX) for: {image_col.name}")
        sparse_index_params = {
            "metric_type": "IP",
            "index_type": "SPARSE_INVERTED_INDEX",
            "params": {"drop_ratio_build": 0.1}
        }
        image_col.create_index(
            field_name="bm25_embedding",
            index_params=sparse_index_params,
            index_name="image_sparse_index"
        )
        logger.info(f"Sparse index created for {image_col.name}.")
    else:
        logger.info(f"Sparse index 'image_sparse_index' already exists for {image_col.name}.")

    image_col.load()
    logger.info(f"Collection {image_col.name} loaded into memory.")
    logger.info("Milvus image indexing process finished.")

if __name__ == "__main__":
    main()