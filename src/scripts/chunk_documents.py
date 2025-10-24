import os
import json
import sys
import uuid
from typing import List, Dict, Any
import glob
import logging

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)

from src.data_processing.chunking_utils import count_tokens, pre_chunking_cleanup
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter


PROCESSED_DIR = os.path.join(project_root, "data", "processed")
CHUNKED_DIR = os.path.join(project_root, "data", "chunked")
DOCSTORE_DIR = os.path.join(project_root, "data", "docstore")  # <--- NEW
DOCSTORE_PATH = os.path.join(DOCSTORE_DIR, "case_studies.json") # <--- NEW

# Strategy 1: Fixed-Size Hierarchical (for textbooks)
HIERARCHICAL_SIZES = [512, 1024, 2048]
HIERARCHICAL_OVERLAP = 50 # 10% of smallest chunk

# Strategy 2: Markdown Hierarchical (for case-studies)
CASE_STUDY_SPLITTER = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "header1")])
CASE_STUDY_CHILD_SPLITTER = MarkdownHeaderTextSplitter(headers_to_split_on=[
    ("##", "header2"),
    ("###", "header3"),
])

def chunk_textbook(text: str) -> List[Dict[str, Any]]:
    """
    Chunks a textbook using the "Fixed-Size Hierarchical" strategy.
    Embeds small chunks (512) and associates them with larger parent chunks.
    """
    logger.info("Applying 'Fixed-Size Hierarchical' chunking (2048, 1024, 512)...")
    chunks = []
    
    # We use RecursiveCharacterTextSplitter to respect paragraphs/newlines
    splitters = {
        size: RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=HIERARCHICAL_OVERLAP,
            length_function=count_tokens
        ) for size in HIERARCHICAL_SIZES
    }
    
    # Create largest parent chunks (2048)
    parent_chunks_2048 = splitters[2048].create_documents([text])
    
    for chunk_2048 in parent_chunks_2048:
        parent_id_2048 = str(uuid.uuid4())
        
        # Create medium chunks (1024) from the 2048 chunk
        parent_chunks_1024 = splitters[1024].create_documents([chunk_2048.page_content])
        
        for chunk_1024 in parent_chunks_1024:
            parent_id_1024 = str(uuid.uuid4())

            # Create smallest chunks (512) from the 1024 chunk
            child_chunks_512 = splitters[512].create_documents([chunk_1024.page_content])
            
            for chunk_512 in child_chunks_512:
                chunk_id_512 = str(uuid.uuid4())
                
                chunks.append({
                    "chunk_id": chunk_id_512,
                    "content": chunk_512.page_content,
                    "level": 0,
                    "chunk_size_tokens": count_tokens(chunk_512.page_content),
                    "parent_chunk_1024": chunk_1024.page_content,
                    "parent_chunk_2048": chunk_2048.page_content,
                })
                
    return chunks

def chunk_case_study(text: str, docstore: Dict[str, str]):
    """
    Chunks a case study using the Docstore strategy:
    1. Splits doc by '# Header 1' (the full case).
    2. Generates a UUID for this full case block.
    3. Saves {uuid: full_case_text} to the docstore.
    4. Splits the case block by '##' and '###' into child chunks.
    5. Stores the child chunk and the parent UUID in the final chunk list.
    """
    logger.info("--- Applying 'Docstore Hierarchy' (Case Study) chunking...")
    final_chunks = []
    
    # Split the entire document by '# Header 1'
    case_report_blocks = CASE_STUDY_SPLITTER.split_text(text)
    
    for case_block in case_report_blocks:
        full_case_text = case_block.page_content
        case_header = case_block.metadata.get('header1', 'Unknown Case')

        # Generate a unique ID for this large text block
        case_block_id = str(uuid.uuid4())
        
        # Add the full text to our docstore dictionary
        docstore[case_block_id] = full_case_text

        # Split this full case block into smaller, semantic child chunks
        child_chunks = CASE_STUDY_CHILD_SPLITTER.split_text(full_case_text)
        
        for child_chunk in child_chunks:
            final_chunks.append({
                "chunk_id": str(uuid.uuid4()),
                "content": child_chunk.page_content, 
                "content_metadata": child_chunk.metadata,
                "case_block_id": case_block_id,
                "case_header": case_header,
                "chunk_size_tokens": count_tokens(child_chunk.page_content),
            })
            
    return final_chunks, docstore

def main():
    """
    Main chunking script.
    Reads from data/processed, applies chunking, saves to data/chunked.
    """
    logger.info("Starting chunking process...")
    
    if not os.path.exists(PROCESSED_DIR):
        logger.error(f"Processed directory not found: {PROCESSED_DIR}")
        return

    os.makedirs(CHUNKED_DIR, exist_ok=True)
    os.makedirs(DOCSTORE_DIR, exist_ok=True)

    # Load the Docstore
    docstore = {}
    if os.path.exists(DOCSTORE_PATH):
        try:
            with open(DOCSTORE_PATH, 'r', encoding='utf-8') as f:
                docstore = json.load(f)
            logger.info(f"Loaded existing Docstore with {len(docstore)} entries.")
        except json.JSONDecodeError:
            logger.warning(f"Could not read existing Docstore at {DOCSTORE_PATH}. Starting new one.")
            docstore = {}
    
    for source_type in os.listdir(PROCESSED_DIR):
        source_type_dir = os.path.join(PROCESSED_DIR, source_type)
        
        if not os.path.isdir(source_type_dir) or source_type == "images":
            continue
        
        logger.info(f"Processing source type: {source_type}")

        output_chunk_dir = os.path.join(CHUNKED_DIR, source_type)
        os.makedirs(output_chunk_dir, exist_ok=True)
        
        for md_file in glob.glob(os.path.join(source_type_dir, "**", "*.md"), recursive=True):

            if "part_" in md_file or 'IDCases' in md_file:
                continue 
            logger.info(f"  Processing file: {md_file}")
            file_path = md_file
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                cleaned_content = pre_chunking_cleanup(content)
                
                if source_type == "textbook":
                    chunk_list = chunk_textbook(cleaned_content)
                elif source_type == "case-studies":
                    chunk_list, docstore = chunk_case_study(cleaned_content, docstore)
                else:
                    logger.warning(f"No chunking strategy for '{source_type}'. Skipping.")
                    continue
                
                relative_path = os.path.relpath(md_file, source_type_dir)
                base_name = os.path.splitext(relative_path)[0]
                output_json_path = os.path.join(output_chunk_dir, f"{base_name}_chunks.json")
                os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
                
                with open(output_json_path, 'w', encoding='utf-8') as f:
                    json.dump({
                        "source_file": md_file,
                        "source_type": source_type,
                        "total_chunks": len(chunk_list),
                        "chunks": chunk_list
                    }, f, indent=2)

                logger.info(f"Saved {len(chunk_list)} chunks to {output_json_path}")

            except Exception as e:
                logger.error(f"Failed to process {md_file}: {e}")

    try:
        with open(DOCSTORE_PATH, 'w', encoding='utf-8') as f:
            json.dump(docstore, f, indent=2)
        logger.info(f"[SUCCESS] Saved Case Study Docstore to {DOCSTORE_PATH} with {len(docstore)} entries.")
    except Exception as e:
        logger.error(f"Failed to save Docstore: {e}", exc_info=True)

    logger.info("Chunking process finished.")

if __name__ == "__main__":
    main()