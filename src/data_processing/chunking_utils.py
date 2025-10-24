import re
from transformers import BertTokenizer
import logging

# Get the logger for this module
logger = logging.getLogger(__name__)

# Initialize the tokenizer
# This MUST match your embedding model
TOKENIZER_MODEL = "emilyalsentzer/Bio_ClinicalBERT"

try:
    logger.info(f"Loading tokenizer: {TOKENIZER_MODEL}...")
    TOKENIZER = BertTokenizer.from_pretrained(TOKENIZER_MODEL)
    logger.info("Tokenizer loaded successfully.")
except Exception as e:
    logger.critical(f"Failed to load tokenizer '{TOKENIZER_MODEL}'.", exc_info=True)
    logger.info("Please ensure 'transformers' is installed and you have an internet connection.")
    logger.error(f"Error: {e}")
    # We raise an error here because continuing without the correct tokenizer is pointless
    raise

def count_tokens(text: str) -> int:
    """
    Counts the number of tokens in a given text string
    using the ClinicalBERT tokenizer.
    """
    # We use encode, not tokenize, to get the actual token IDs
    # add_special_tokens=False ensures we only count tokens in the text itself
    return len(TOKENIZER.encode(text, add_special_tokens=False))

def pre_chunking_cleanup(text: str) -> str:
    """
    Applies all preprocessing *before* chunking.
    - Lowercases text
    - Removes non-informative content (headers, footers, page nums)
    - Removes bibliographies
    - Normalizes whitespace
    """
    logger.info("Applying pre-chunking cleanup...")

    # 1. Lowercase the entire text
    text = text.lower()
    
    # 2. Remove common headers/footers (customize as needed)
    # Regex for "chapter X: ..." or "page X"
    text = re.sub(r'^(chapter \d+:.*|page \d+)\s*$', '', text, flags=re.MULTILINE | re.IGNORECASE)
    
    # 3. Remove figure captions (assuming they start with "figure X:")
    text = re.sub(r'^figure \d+:.*$', '', text, flags=re.MULTILINE | re.IGNORECASE)
    
    # 4. Remove bibliographies/references sections
    # This regex finds a "references" or "bibliography" header 
    # and removes everything that follows it.
    text = re.split(r'^(references|bibliography)\s*$', text, flags=re.MULTILINE | re.IGNORECASE)[0]
    
    # 5. Remove Table of Contents sections
    text = re.split(r'^(table of contents)\s*$', text, flags=re.MULTILINE | re.IGNORECASE)[0]

    # 6. Normalize whitespace
    # Consolidate 3 or more newlines into two
    text = re.sub(r'(\n\s*){3,}', '\n\n', text)
    # Remove leading/trailing whitespace from the whole document
    text = text.strip()

    # 7. Simple deduplication: Remove consecutive duplicate lines
    lines = text.split('\n')
    deduplicated_lines = []
    for line in lines:
        if not deduplicated_lines or line != deduplicated_lines[-1]:
            deduplicated_lines.append(line)
    text = '\n'.join(deduplicated_lines)

    return text