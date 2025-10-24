import os
import json
import sys
import uuid
from typing import List, Dict, Any
import glob
import logging

# Add 'src' to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Setup logging
logger = logging.getLogger(__name__)


# Import chunking utilities
from src.data_processing.chunking_utils import count_tokens, pre_chunking_cleanup

# Import LangChain splitters
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter

# --- Configuration ---
PROCESSED_DIR = os.path.join(project_root, "data", "processed")
CHUNKED_DIR = os.path.join(project_root, "data", "chunked")

# Strategy 1: Fixed-Size Hierarchical (for textbooks)
# Define chunk sizes from smallest to largest
HIERARCHICAL_SIZES = [512, 1024, 2048]
HIERARCHICAL_OVERLAP = 50 # ~10% of smallest chunk

# Strategy 2: Markdown Hierarchical (for case-studies)
MARKDOWN_SPLITTERS = [
    ("#", "header1"),
    ("##", "header2"),
    ("###", "header3"),
]
# ---------------------

def chunk_textbook(text: str) -> List[Dict[str, Any]]:
    """
    Chunks a textbook using the "Fixed-Size Hierarchical" strategy.
    Embeds small chunks (512) and associates them with larger parent chunks.
    """
    logger.info("Applying 'Fixed-Size Hierarchical' chunking (2048, 1024, 512)...")
    chunks = []
    
    # Initialize splitters for each level
    # We use RecursiveCharacterTextSplitter to respect paragraphs/newlines
    splitters = {
        size: RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=HIERARCHICAL_OVERLAP,
            length_function=count_tokens
        ) for size in HIERARCHICAL_SIZES
    }
    
    # 1. Create largest parent chunks (2048)
    parent_chunks_2048 = splitters[2048].create_documents([text])
    
    for chunk_2048 in parent_chunks_2048:
        parent_id_2048 = str(uuid.uuid4())
        
        # 2. Create medium chunks (1024) from the 2048 chunk
        parent_chunks_1024 = splitters[1024].create_documents([chunk_2048.page_content])
        
        for chunk_1024 in parent_chunks_1024:
            parent_id_1024 = str(uuid.uuid4())

            # 3. Create smallest chunks (512) from the 1024 chunk
            # These are the chunks we will eventually embed
            child_chunks_512 = splitters[512].create_documents([chunk_1024.page_content])
            
            for chunk_512 in child_chunks_512:
                chunk_id_512 = str(uuid.uuid4())
                
                chunks.append({
                    "chunk_id": chunk_id_512,
                    "content": chunk_512.page_content,
                    "level": 0, # Smallest level
                    "chunk_size_tokens": count_tokens(chunk_512.page_content),
                    "parent_chunk_1024": chunk_1024.page_content,
                    "parent_chunk_2048": chunk_2048.page_content,
                })
                
    return chunks

def chunk_case_study(text: str) -> List[Dict[str, Any]]:
    """
    Chunks a case study using the "Pure Hierarchical" (Markdown) strategy.
    """
    logger.info("Applying 'Pure Hierarchical' (Markdown) chunking...")
    chunks = []
    
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=MARKDOWN_SPLITTERS)
    md_chunks = markdown_splitter.split_text(text)
    
    for i, chunk in enumerate(md_chunks):
        chunk_id = str(uuid.uuid4())
        
        # Get parent header (if one exists)
        parent_header = ""
        if i > 0 and 'header1' in chunk.metadata:
            # Find the most recent header1
            for j in range(i - 1, -1, -1):
                if 'header1' in md_chunks[j].metadata:
                    parent_header = md_chunks[j].metadata['header1']
                    break
        
        chunks.append({
            "chunk_id": chunk_id,
            "content": chunk.page_content,
            "metadata": chunk.metadata,
            "parent_header": parent_header,
            "chunk_size_tokens": count_tokens(chunk.page_content),
        })
        
    return chunks

def chunk_para_split(text: str, max_chunk_size: int = 1000, overlap: int = 100) -> List[Dict[str, Any]]:
    """
    Chunks a case study using Markdown headers first, and then further splits
    large sections into paragraph-based subchunks up to max_chunk_size.
    """
    logger.info("Applying 'Hierarchical + Paragraph' chunking...")
    chunks = []

    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=MARKDOWN_SPLITTERS)
    md_chunks = markdown_splitter.split_text(text)

    for i, chunk in enumerate(md_chunks):
        content = chunk.page_content.strip()
        metadata = chunk.metadata
        parent_header = ""

        # Find parent header (if applicable)
        if i > 0 and "header1" in metadata:
            for j in range(i - 1, -1, -1):
                if "header1" in md_chunks[j].metadata:
                    parent_header = md_chunks[j].metadata["header1"]
                    break

        # --- Paragraph-based splitting ---
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        current_chunk = ""
        current_tokens = 0

        for para in paragraphs:
            para_tokens = count_tokens(para)
            if current_tokens + para_tokens <= max_chunk_size:
                current_chunk += ("\n\n" + para) if current_chunk else para
                current_tokens += para_tokens
            else:
                # Save the current chunk
                if current_chunk:
                    chunks.append({
                        "chunk_id": str(uuid.uuid4()),
                        "content": current_chunk.strip(),
                        "metadata": metadata,
                        "parent_header": parent_header,
                        "chunk_size_tokens": current_tokens,
                    })
                # Start new chunk (carry overlap if needed)
                current_chunk = para
                current_tokens = para_tokens

        # Add the final chunk for this section
        if current_chunk:
            chunks.append({
                "chunk_id": str(uuid.uuid4()),
                "content": current_chunk.strip(),
                "metadata": metadata,
                "parent_header": parent_header,
                "chunk_size_tokens": current_tokens,
            })

    logger.info(f"Generated {len(chunks)} chunks (with max size {max_chunk_size})")
    return chunks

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
    
    for source_type in os.listdir(PROCESSED_DIR):
        source_type_dir = os.path.join(PROCESSED_DIR, source_type)
        
        if not os.path.isdir(source_type_dir) or source_type == "images":
            continue

        logger.info(f"Processing source type: {source_type}")

        output_chunk_dir = os.path.join(CHUNKED_DIR, source_type)
        os.makedirs(output_chunk_dir, exist_ok=True)
        

        for md_file in glob.glob(os.path.join(source_type_dir, "**", "*.md"), recursive=True):
            logger.info(f"  Processing file: {md_file}")
            file_path = md_file
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                cleaned_content = pre_chunking_cleanup(content)
                
                if source_type == "textbook":
                    logger.info("    [*] Textbook source type detected. Using 'Fixed-Size Hierarchical' chunking.")
                    chunk_list = chunk_textbook(cleaned_content)
                elif source_type == "case-studies":
                    logger.info("    [*] Case-studies source type detected. Using 'Pure Hierarchical' (Markdown) chunking.")
                    chunk_list = chunk_case_study(cleaned_content)
                elif source_type == "web":
                    print(f"source path : {md_file}")
                    logger.info("    [*] Web source type detected. Using 'Pure Hierarchical' (Markdown) chunking.")
                    chunk_list = chunk_para_split(cleaned_content)
                else:
                    print(f"    [!] No chunking strategy for '{source_type}'. Skipping.")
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

    logger.info("Chunking process finished.")

if __name__ == "__main__":
    main()