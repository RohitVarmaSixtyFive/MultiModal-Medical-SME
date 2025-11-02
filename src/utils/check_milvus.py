import os
import sys
import logging
from pymilvus import connections, utility, Collection

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
MILVUS_DB_DIR = os.path.join(project_root, "data", "milvus_db")
DB_PATH = os.path.join(MILVUS_DB_DIR, "milvus.db")
MILVUS_ALIAS = "inspector"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

def connect():
    """Connects to the Milvus Lite database file."""
    if not os.path.exists(DB_PATH):
        logging.error(f"Database file not found at: {DB_PATH}")
        logging.error("Please run your 'index_documents.py' script first to create it.")
        sys.exit(1)
        
    try:
        connections.connect(
            alias=MILVUS_ALIAS,
            uri=DB_PATH
        )
        logging.info(f"Connected to {DB_PATH}")
    except Exception as e:
        logging.error(f"Failed to connect to Milvus Lite DB: {e}")
        sys.exit(1)

def inspect_database():
    """Inspects the database and prints its contents."""
    connect()
    
    try:
        # List all collections
        collections = utility.list_collections(using=MILVUS_ALIAS)
        logging.info(f"Found {len(collections)} collections: {collections}\n")
        
        if not collections:
            logging.warning("No collections found in the database.")
            return

        # Inspect each collection
        for col_name in collections:
            print(f"Inspecting Collection: '{col_name}'\n")
            
            try:
                collection = Collection(col_name, using=MILVUS_ALIAS)
                collection.load()

                count = collection.num_entities
                print(f"  Status: Loaded")
                print(f"  Entities: {count}")

                print("\n  Schema:")
                for field in collection.schema.fields:
                    print(f"    - Field: '{field.name}', Type: {field.dtype}")

                print("\n  Indexes:")
                if collection.indexes:
                    for index in collection.indexes:
                        print(f"    - Index Name: '{index.index_name}'")
                        print(f"      Field: '{index.field_name}'")
                else:
                    print("    - No indexes found.")
                
                collection.release()
            except Exception as e:
                logging.error(f"  Failed to inspect collection '{col_name}': {e}")
            
            print("\n")

    finally:
        connections.disconnect(MILVUS_ALIAS)
        logging.info("Disconnected from Milvus.")

if __name__ == "__main__":
    inspect_database()