import os
import json
import sys
import uuid
import logging
from typing import List, Dict, Any

# Add 'src' to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import and setup the logger
try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)

# Get the logger for this module
logger = logging.getLogger(__name__)

from src.data_processing.chunking_utils import count_tokens, pre_chunking_cleanup
from langchain.text_splitter import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter

# --- Configuration ---
PROCESSED_DIR = os.path.join(project_root, "data", "processed")
CHUNKED_DIR = os.path.join(project_root, "data", "chunked")
HIERARCHICAL_SIZES = [512, 1024, 2048]
HIERARCHICAL_OVERLAP = 50
MARKDOWN_SPLITTERS = [("#", "header1"), ("##", "header2"), ("###", "header3")]
# ---------------------

def chunk_textbook(text: str) -> List[Dict[str, Any]]:
    logger.info("Applying 'Fixed-Size Hierarchical' chunking (2048, 1024, 512)...")
    chunks = []
    splitters = {
        size: RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=HIERARCHICAL_OVERLAP,
            length_function=count_tokens
        ) for size in HIERARCHICAL_SIZES
    }
    
    parent_chunks_2048 = splitters[2048].create_documents([text])
    
    for chunk_2048 in parent_chunks_2048:
        parent_chunks_1024 = splitters[1024].create_documents([chunk_2048.page_content])
        
        for chunk_1024 in parent_chunks_1024:
            child_chunks_512 = splitters[512].create_documents([chunk_1024.page_content])
            
            for chunk_512 in child_chunks_512:
                chunks.append({
                    "chunk_id": str(uuid.uuid4()),
                    "content": chunk_512.page_content,
                    "level": 0,
                    "chunk_size_tokens": count_tokens(chunk_512.page_content),
                    "parent_chunk_1024": chunk_1024.page_content,
                    "parent_chunk_2048": chunk_2048.page_content,
                })
    return chunks

def chunk_case_study(text: str) -> List[Dict[str, Any]]:
    logger.info("Applying 'Pure Hierarchical' (Markdown) chunking...")
    chunks = []
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=MARKDOWN_SPLITTERS)
    md_chunks = markdown_splitter.split_text(text)
    
    for i, chunk in enumerate(md_chunks):
        parent_header = ""
        if i > 0 and 'header1' in chunk.metadata:
            for j in range(i - 1, -1, -1):
                if 'header1' in md_chunks[j].metadata:
                    parent_header = md_chunks[j].metadata['header1']
                    break
        
        chunks.append({
            "chunk_id": str(uuid.uuid4()),
            "content": chunk.page_content,
            "metadata": chunk.metadata,
            "parent_header": parent_header,
            "chunk_size_tokens": count_tokens(chunk.page_content),
        })
    return chunks

def main():
    logger.info("Starting chunking process...")
    
    if not os.path.exists(PROCESSED_DIR):
        logger.error(f"Processed directory not found: {PROCESSED_DIR}")
        return

    os.makedirs(CHUNKED_DIR, exist_ok=True)
    
    for source_type in os.listdir(PROCESSED_DIR):
        source_type_dir = os.path.join(PROCESSED_DIR, source_type)
        
        if not os.path.isdir(source_type_dir) or source_type == "images":
            continue
            
        logger.info(f"Processing source type: {source_type}")
        
        output_chunk_dir = os.path.join(CHUNKED_DIR, source_type)
        os.makedirs(output_chunk_dir, exist_ok=True)
        
        for md_file in os.listdir(source_type_dir):
            if not md_file.endswith(".md"):
                continue
                
            logger.info(f"Processing file: {md_file}")
            file_path = os.path.join(source_type_dir, md_file)
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                cleaned_content = pre_chunking_cleanup(content)
                
                if source_type == "textbook":
                    chunk_list = chunk_textbook(cleaned_content)
                elif source_type == "case-studies":
                    chunk_list = chunk_case_study(cleaned_content)
                else:
                    logger.warning(f"No chunking strategy for '{source_type}'. Skipping file {md_file}.")
                    continue
                
                output_data = {
                    "source_file": md_file,
                    "source_type": source_type,
                    "total_chunks": len(chunk_list),
                    "chunks": chunk_list
                }
                
                base_name = os.path.splitext(md_file)[0]
                output_json_path = os.path.join(output_chunk_dir, f"{base_name}_chunks.json")
                
                with open(output_json_path, 'w', encoding='utf-8') as f:
                    json.dump(output_data, f, indent=2)
                    
                logger.info(f"Saved {len(chunk_list)} chunks to {output_json_path}")

            except Exception as e:
                logger.error(f"Failed to process {md_file}", exc_info=True)

    logger.info("Chunking process finished.")

if __name__ == "__main__":
    main()