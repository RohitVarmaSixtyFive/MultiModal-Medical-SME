import os
import json
import sys
import logging

# Add the 'src' directory to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import and setup the logger
# This will configure the root logger
try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)

# Get the logger for this specific module
logger = logging.getLogger(__name__)

# Import parser functions
from src.data_processing.landing_ai_parser import extract_content_with_landing_ai
from src.data_processing.docling_parser import parse_with_docling
from src.data_processing.standard_parser import extract_text_standard

# --- Configuration ---
CORPUS_DIR = os.path.join(project_root, "data", "corpus")
PROCESSED_DIR = os.path.join(project_root, "data", "processed")
IMAGE_DIR = os.path.join(PROCESSED_DIR, "images")
IMAGE_METADATA_PATH = os.path.join(PROCESSED_DIR, "image_metadata.json")
# ---------------------


def main():
    """
    Main preprocessing script.
    Walks the corpus, finds metadata.json files, and processes
    documents based on the defined logic.
    """
    logger.info("Starting preprocessing pipeline...")
    logger.info(f"Corpus directory: {CORPUS_DIR}")
    logger.info(f"Output directory: {PROCESSED_DIR}")
    
    # Ensure all output directories exist
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(IMAGE_DIR, exist_ok=True)
    
    # This will store all image metadata from LandingAI
    all_image_metadata = []

    # Walk through the corpus directory
    for root, dirs, files in os.walk(CORPUS_DIR):
        if "metadata.json" in files:
            metadata_path = os.path.join(root, "metadata.json")
            logger.info(f"Found metadata at: {metadata_path}")
            
            try:
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    metadata_config = json.load(f)
                
                files_to_process = metadata_config.get("files", [])
                
                for file_info in files_to_process:
                    
                    file_name = file_info["file_name"]
                    source_type = file_info["source_type"]
                    source_path_or_url = file_info["source_path"]
                    
                    # For local files, construct the full path
                    # For web URLs, source_path_or_url is already the full URL
                    if source_type != "web":
                        source_path_or_url = os.path.join(root, file_name)
                        if not os.path.exists(source_path_or_url):
                            logger.warning(f"File not found, skipping: {source_path_or_url}")
                            continue
                    
                    logger.info(f"Processing: {file_name}")
                    
                    markdown_content = None
                    
                    # Get file extension for standard parser fallback
                    file_ext = os.path.splitext(file_name)[1].lower()
                    if source_type == "web":
                        file_ext = ".url"

                    # --- Parser Selection Logic ---
                    try:
                        if file_info.get("extract_images", False):
                            # 1. Use LandingAI
                            # This function saves images internally and returns metadata
                            markdown_content, image_meta = extract_content_with_landing_ai(
                                source_path_or_url, IMAGE_DIR
                            )
                            if image_meta:
                                all_image_metadata.extend(image_meta)
                        else:
                            # 2. Try Docling (for text-only hierarchical)
                            try:
                                markdown_content = parse_with_docling(source_path_or_url)
                            except Exception as e1:
                                # 3. Fallback to Standard Parser
                                logger.warning(f"Docling failed for {file_name}, trying standard parser. Error: {e1}")
                                markdown_content = extract_text_standard(source_path_or_url, file_ext)
                                
                    except Exception as e_main:
                        if markdown_content is None:
                            logger.error(f"Primary parser failed for {file_name}", exc_info=True)
                            logger.info(f"Attempting standard fallback parser for {file_name}...")
                            try:
                                markdown_content = extract_text_standard(source_path_or_url, file_ext)
                            except Exception as e_fallback:
                                logger.critical(f"All parsers failed for {file_name}", exc_info=True)
                                continue 
                    # ------------------------------

                    # --- Save Markdown Output ---
                    if markdown_content is not None:
                        output_dir = os.path.join(PROCESSED_DIR, source_type)
                        os.makedirs(output_dir, exist_ok=True)
                        
                        base_name = os.path.splitext(file_name)[0]
                        output_md_path = os.path.join(output_dir, f"{base_name}.md")
                        os.makedirs(os.path.dirname(output_md_path), exist_ok=True)
                        
                        try:
                            with open(output_md_path, "w", encoding="utf-8") as f:
                                f.write(markdown_content)
                            logger.info(f"Saved markdown to: {output_md_path}")
                        except Exception as e:
                            logger.error(f"Failed to save markdown file: {output_md_path}", exc_info=True)
                    else:
                         logger.error(f"No content extracted for {file_name}. Skipping save.")


            except json.JSONDecodeError as e:
                logger.error(f"Invalid JSON in {metadata_path}", exc_info=True)
            except Exception as e:
                logger.error(f"Unexpected error processing {metadata_path}", exc_info=True)

    # --- Save the master image metadata map ---
    try:
        with open(IMAGE_METADATA_PATH, "w", encoding="utf-8") as f:
            json.dump(all_image_metadata, f, indent=4)
        logger.info(f"Master image metadata map saved to: {IMAGE_METADATA_PATH}")
    except Exception as e:
        logger.error("Failed to save master image metadata", exc_info=True)

    logger.info("Preprocessing pipeline finished.")


if __name__ == "__main__":
    main()