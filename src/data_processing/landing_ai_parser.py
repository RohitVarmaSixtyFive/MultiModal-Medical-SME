import os
import sys
import dotenv
import tempfile
import shutil
import logging
from agentic_doc.parse import parse

logger = logging.getLogger(__name__)

# Import clean_text from standard_parser in the same directory
try:
    from .standard_parser import clean_text
except ImportError:
    # Fallback for running script directly
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from src.data_processing.standard_parser import clean_text

dotenv.load_dotenv()

def _check_api_key():
    """Checks for the correct LandingAI API key."""
    # agentic-doc requires VISION_AGENT_API_KEY
    if not os.environ.get("VISION_AGENT_API_KEY"):
        logger.warning("VISION_AGENT_API_KEY is not set in your .env file.")
        # Fallback: Check for the old key and use it
        if os.environ.get("LANDING_AI_API_KEY"):
            logger.info("Found old LANDING_AI_API_KEY. Using it for agentic-doc.")
            os.environ["VISION_AGENT_API_KEY"] = os.environ["LANDING_AI_API_KEY"]
        else:
            logger.error("No LandingAI API key found. Please set VISION_AGENT_API_KEY in your .env file.")
            return False
    return True

def extract_content_with_landing_ai(file_path: str, images_output_dir: str):
    """
    Parses a document with agentic-doc, extracts all text, 
    and saves only figure/table images.
    
    This uses the agentic-doc library which supports long documents.
    
    Returns:
        - full_text (str): The combined, cleaned text of the document.
        - image_metadata (list): A list of dicts for extracted images.
    """
    if not _check_api_key():
        raise Exception("LandingAI API key (VISION_AGENT_API_KEY) is not set.")

    logger.info(f"--- Parsing with Landing AI (agentic-doc): {file_path}")
    
    full_text = ""
    image_metadata = []

    try:
        with tempfile.TemporaryDirectory() as temp_grounding_dir:
            # 1. Parse the doc. agentic-doc handles large files automatically.
            # It saves ALL groundings (text + images) to a temp dir.
            results = parse(
                file_path,
                grounding_save_dir=temp_grounding_dir
            )
            
            if not results:
                logger.warning(f"agentic-doc returned no results for {file_path}")
                return "", []

            result = results[0]
            # save result in file dir
            with open(os.path.join(os.path.dirname(file_path), os.path.basename(file_path) + ".json"), 'w', encoding='utf-8') as f:
                f.write(result.json())
                
            full_text = result.markdown
            
            # 2. Iterate chunks and filter for *only* figures and tables
            if not result.chunks:
                logger.warning(f"No chunks found in {file_path}")
                return clean_text(full_text), []
                
            for chunk in result.chunks:
                # Check chunk type using string (same as old parser)
                chunk_type = getattr(chunk, 'chunk_type', None)
                
                if chunk_type in ['figure', 'table']:
                    caption = getattr(chunk, 'text', '')
                    chunk_id = getattr(chunk, 'chunk_id', None)
                    
                    if chunk_id and chunk.grounding:
                        # Get the path to the snippet image in the temp dir
                        print("Saving figure")
                        temp_image_path = chunk.grounding[0].image_path
                        
                        if temp_image_path and os.path.exists(temp_image_path):
                            # Define the final, permanent path
                            image_filename = os.path.basename(temp_image_path)
                            final_image_path = os.path.join(images_output_dir, image_filename)
                            
                            # 3. Copy *only* this image to the permanent dir
                            shutil.copy(temp_image_path, final_image_path)
                            
                            # 4. Add to metadata list
                            image_metadata.append({
                                "chunk_id": chunk_id,
                                "source_file": os.path.basename(file_path),
                                "saved_image_path": final_image_path,
                                "markdown_caption": clean_text(caption)
                            })
        
        # Return markdown and the filtered list of image metadata
        return clean_text(full_text), image_metadata

    except Exception as e:
        logger.error(f"agentic-doc parsing failed for {file_path}: {e}")
        raise