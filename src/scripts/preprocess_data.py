import os
import json
import sys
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

from src.data_processing.web_parser import process_web_corpus
from src.data_processing.landing_ai_parser import extract_content_with_landing_ai
from src.data_processing.docling_parser import parse_with_docling
from src.data_processing.standard_parser import extract_text_standard
from src.data_processing.organize_case_reports import clean_case_reports_book, clean_case_reports_IDCases

CORPUS_DIR = os.path.join(project_root, "data", "corpus")
PROCESSED_DIR = os.path.join(project_root, "data", "processed")
IMAGE_DIR = os.path.join(PROCESSED_DIR, "images")
IMAGE_METADATA_PATH = os.path.join(PROCESSED_DIR, "image_metadata.json")


def main():
    """
    Main preprocessing script.
    Walks the corpus, finds metadata.json files, and processes
    documents based on the defined logic.
    """
    logger.info("Starting preprocessing pipeline...")
    logger.info(f"Corpus directory: {CORPUS_DIR}")
    logger.info(f"Output directory: {PROCESSED_DIR}")
    
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(IMAGE_DIR, exist_ok=True)
    
    all_image_metadata = []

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
                    if "web" not in source_type:
                        source_path_or_url = os.path.join(root, file_name)
                        if not os.path.exists(source_path_or_url):
                            logger.warning(f"File not found, skipping: {source_path_or_url}")
                            continue

                    # Skip already exiting processed files
                    output_md_path = os.path.join(os.path.join(PROCESSED_DIR, source_type), f"{os.path.splitext(file_name)[0]}.md")
                    if os.path.exists(output_md_path):
                        logger.info(f"Skipping already processed file: {output_md_path}")
                        continue

                    logger.info(f"Processing: {file_name}")
                    
                    markdown_content = None
                    
                    file_ext = os.path.splitext(file_name)[1].lower()
                    if "web" in source_type:
                        file_ext = ".url"
                        markdown_content = process_web_corpus(source_path_or_url)
                    else:
                        try:
                            if file_info.get("extract_images", False):
                                # Use LandingAI
                                base_name = os.path.splitext(file_name)[0]
                                output_json_path = os.path.join(PROCESSED_DIR, source_type, f"{base_name}.json")
                                output_images_folder = os.path.join(IMAGE_DIR, source_type, base_name)
                                markdown_content, image_meta = extract_content_with_landing_ai(
                                    source_path_or_url, output_json_path, output_images_folder
                                )
                                if image_meta:
                                    all_image_metadata.extend(image_meta)
                            else:
                                # Try Docling (for text-only markdown)
                                markdown_content = parse_with_docling(source_path_or_url)
                                    
                        except Exception as e_main:
                            if markdown_content is None:
                                logger.error(f"Primary parser failed for {file_name}", exc_info=True)
                                logger.info(f"Attempting standard fallback parser for {file_name}...")
                                try:
                                    markdown_content = extract_text_standard(source_path_or_url, file_ext)
                                except Exception as e_fallback:
                                    logger.critical(f"All parsers failed for {file_name}", exc_info=True)
                                    continue 
                    
                    if source_type == "case-studies/books":
                        markdown_content = clean_case_reports_book(markdown_content)
                    elif source_type == "case-studies":
                        markdown_content = clean_case_reports_IDCases(markdown_content)

                    # Save Markdown Output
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

    try:
        if all_image_metadata:
            with open(IMAGE_METADATA_PATH, "w", encoding="utf-8") as f:
                json.dump(all_image_metadata, f, indent=4)
        logger.info(f"Master image metadata map saved to: {IMAGE_METADATA_PATH}")
    except Exception as e:
        logger.error("Failed to save master image metadata", exc_info=True)

    logger.info("Preprocessing pipeline finished.")


if __name__ == "__main__":
    main()