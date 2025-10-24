import json
import os
import sys
import dotenv
import logging
from agentic_doc.parse import parse
from PIL import Image
import fitz 

try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)

try:
    from .standard_parser import clean_text
except ImportError:
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from src.data_processing.standard_parser import clean_text

dotenv.load_dotenv()

def crop_and_save_image(pdf_path, chunk_id, chunk_type, grounding_box, page_number, output_dir):
    filename = f"{chunk_type}_{chunk_id}.png"
    output_path = os.path.join(output_dir, filename)
    
    zoom_factor = 2 
    matrix = fitz.Matrix(zoom_factor, zoom_factor)

    try:
        doc = fitz.open(pdf_path)
        page = doc[page_number] 
        pix = page.get_pixmap(matrix=matrix) 
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        left = grounding_box.get('l', 0) * pix.width
        top = grounding_box.get('t', 0) * pix.height
        right = grounding_box.get('r', 0) * pix.width
        bottom = grounding_box.get('b', 0) * pix.height

        cropped_image = image.crop((left, top, right, bottom))
        cropped_image.save(output_path)
        
        logger.info(f"Saved cropped image for chunk {chunk_id} at {output_path}")

    except Exception as e:
        logger.error(f"Failed to process images from {chunk_id}: {e}")
    finally:
        if 'doc' in locals() and doc:
            doc.close()


def extract_content_with_landing_ai(file_path: str, output_json_path: str, images_output_dir: str):
    """
    Parses a document with agentic-doc, extracts all text, 
    and saves figure/table images along with raw landing AI output.
    
    Returns:
        - full_text (str): The combined, cleaned text of the document.
        - image_metadata (list): A list of dicts for extracted images.
    """
    
    full_text = ""
    image_metadata = []
    os.makedirs(images_output_dir, exist_ok=True)

    try:
        # Parse the doc. agentic-doc handles large files automatically
        if os.path.exists(output_json_path):
            logger.info(f"Loading existing agentic-doc output from {output_json_path}")
            with open(output_json_path, 'r', encoding='utf-8') as f:
                result = json.load(f)
        else:
            logger.info(f"Parsing document with agentic-doc: {file_path}")
            results = parse(file_path)
            
            if not results:
                logger.warning(f"agentic-doc returned no results for {file_path}")
                return "", []

            result = results[0].model_dump_json()
            os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
            with open(output_json_path, 'w', encoding='utf-8') as f:
                f.write(result)
            result = json.loads(result)

        full_text = result.get('markdown', "")
        
        # Iterate chunks and filter for figures and tables
        if not result['chunks']:
            logger.warning(f"No chunks found in {file_path}")
            return clean_text(full_text), []
            
        for chunk in result['chunks']:
            chunk_type = chunk.get('chunk_type', None)
            
            if chunk_type in ['figure', 'table']:
                caption = chunk.get('text', '')
                chunk_id = chunk.get('chunk_id', None)
                grounding = chunk.get('grounding', [])[0]
                page = grounding.get('page', None) if grounding else None
                box = grounding.get('box', None) if grounding else None

                if box and page is not None:
                    crop_and_save_image(
                        pdf_path=file_path,
                        chunk_id=chunk_id,
                        chunk_type=chunk_type,
                        grounding_box=box,
                        page_number=page,
                        output_dir=images_output_dir
                    )
                    image_metadata.append({
                            "chunk_id": chunk_id,
                            "source_file": os.path.basename(file_path),
                            "saved_image_path": os.path.join(images_output_dir, f"{chunk_type}_{chunk_id}.png"),
                            "markdown_caption": clean_text(caption)
                        })
                        
        return clean_text(full_text), image_metadata

    except Exception as e:
        logger.error(f"agentic-doc parsing failed for {file_path}: {e}")
        raise
