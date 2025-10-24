import logging
import os
import sys
import requests
from bs4 import BeautifulSoup

try:
    from .standard_parser import clean_text
except ImportError:
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from src.data_processing.standard_parser import clean_text

logger = logging.getLogger(__name__)

def process_web_corpus(url: str) -> str:
    """
    Parses a web document using a web parser to get hierarchical markdown.
    This is intended for documents *without* image extraction.
    """
    logger.info(f"Parsing with Web Parser: {url}")
    try:
        response = requests.get(url)
        response.raise_for_status()
        
        # Parse HTML
        soup = BeautifulSoup(response.content, 'html.parser')
        markdown_content = []
        
        # Extract main title (usually in h1 or title)
        title = soup.find('h1')
        if title:
            markdown_content.append(f"# {clean_text(title.get_text())}\n")

        main_content = soup.find('body')
        
        if main_content:
            # Track processed elements to avoid duplicates
            processed_elements = set()
            
            # Process all elements in order (headers and paragraphs)
            for element in main_content.find_all(['h2', 'h3', 'h4', 'p']):
                if element in processed_elements:
                    continue
                
                processed_elements.add(element)
                
                if element.name in ['h2', 'h3', 'h4']:
                    header_text = clean_text(element.get_text())
                    if header_text:
                        markdown_content.append(f"\n## {header_text}\n")
                elif element.name == 'p':
                    p_text = clean_text(element.get_text())
                    if p_text and len(p_text) > 10:
                        markdown_content.append(f"{p_text}\n")

        return '\n'.join(markdown_content)
    
    except Exception as e:
        logger.error(f"Web parser failed for {url}", exc_info=True)
        raise