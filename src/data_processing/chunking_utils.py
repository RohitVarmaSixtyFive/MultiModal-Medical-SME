import re
from sentence_transformers import SentenceTransformer
import logging
import sys

try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)

TOKENIZER_MODEL = "pritamdeka/S-PubMedBert-MS-MARCO"

try:
    logger.info(f"Loading tokenizer: {TOKENIZER_MODEL}...")
    TOKENIZER = SentenceTransformer(TOKENIZER_MODEL).tokenizer
    logger.info("Tokenizer loaded successfully.")
except Exception as e:
    logger.critical(f"Failed to load tokenizer '{TOKENIZER_MODEL}'.", exc_info=True)
    logger.info("Please ensure 'transformers' is installed and you have an internet connection.")
    logger.error(f"Error: {e}")
    raise

def count_tokens(text: str) -> int:
    """
    Counts the number of tokens in a given text string
    using the PubMedBERT tokenizer.
    """
    return len(TOKENIZER.encode(text, add_special_tokens=False))

def pre_chunking_cleanup(text: str) -> str:
    """
    Applies all preprocessing before chunking.
    - Lowercases text
    - Removes non-informative content (headers, footers, page nums)
    - Removes bibliographies
    - Normalizes whitespace
    """
    logger.info("Applying pre-chunking cleanup...")

    text = text.lower()
    
    # Remove common headers/footers like "chapter X: ..." or "page X"
    text = re.sub(r'^(chapter \d+:.*|page \d+)\s*$', '', text, flags=re.MULTILINE | re.IGNORECASE)
    
    # Remove figure captions "figure X:"
    text = re.sub(r'^figure \d+:.*$', '', text, flags=re.MULTILINE | re.IGNORECASE)
    
    # Remove bibliographies/references sections
    text = re.split(r'^(references|bibliography)\s*$', text, flags=re.MULTILINE | re.IGNORECASE)[0]
    
    # Remove Table of Contents sections
    text = re.split(r'^(table of contents)\s*$', text, flags=re.MULTILINE | re.IGNORECASE)[0]

    # Normalize whitespace
    text = re.sub(r'(\n\s*){3,}', '\n\n', text)
    text = text.strip()

    # Simple deduplication
    lines = text.split('\n')
    deduplicated_lines = []
    for line in lines:
        if not deduplicated_lines or line != deduplicated_lines[-1]:
            deduplicated_lines.append(line)
    text = '\n'.join(deduplicated_lines)

    return text