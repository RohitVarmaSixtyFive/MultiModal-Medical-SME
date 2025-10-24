from docling.document_converter import DocumentConverter
import logging
import sys


try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)

def parse_with_docling(file_path: str) -> str:
    """
    Parses a document using Docling to get hierarchical markdown.
    This is intended for documents *without* image extraction.
    """
    logger.info(f"Parsing with Docling: {file_path}")
    try:
        converter = DocumentConverter()
        result = converter.convert(file_path)
        doc = result.document
        
        if not doc:
             raise Exception("Docling result.document is None.")
             
        output = doc.export_to_markdown()
        
        if not output:
             raise Exception("Docling returned empty content.")

        return output

    except Exception as e:
        logger.error(f"Docling parser failed for {file_path}", exc_info=True)
        raise