import fitz
import docx
import pptx
import markdown
import re
from ftfy import fix_text
import requests
from bs4 import BeautifulSoup, NavigableString
import logging

logger = logging.getLogger(__name__)

def clean_text(text: str) -> str:
    """
    Applies text cleaning while preserving essential whitespace for hierarchy.
    
    - Fixes encoding and unicode errors.
    - Normalizes multiple spaces into a single space (but not newlines).
    - Consolidates 3 or more newlines into a maximum of two (a paragraph break).
    - Removes markdown-like tags (which LandingAI might produce).
    - Strips leading/trailing whitespace from the whole document.
    """
    if not text:
        return ""
        
    text = fix_text(text)
    text = re.sub(r'<a id=.*?></a>\n\n', '', text)
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
    text = re.sub(r' +', ' ', text)
    text = re.sub(r'(\n\s*){3,}', '\n\n', text)
    return text.strip()

def parse_pdf(file_path: str) -> str:
    """Extracts text from a PDF file, preserving page breaks."""
    text = ""
    try:
        with fitz.open(file_path) as doc:
            for page in doc:
                text += page.get_text() + "\n\n"
        return clean_text(text)
    except Exception as e:
        logger.error(f"Error parsing PDF {file_path}: {e}")
        raise # Re-raise to be caught by main script

def parse_docx(file_path: str) -> str:
    """Extracts text from a DOCX file, preserving paragraphs."""
    text = ""
    try:
        doc = docx.Document(file_path)
        for para in doc.paragraphs:
            if para.text:
                text += para.text + "\n"
        return clean_text(text)
    except Exception as e:
        logger.error(f"Error parsing DOCX {file_path}: {e}")
        raise

def parse_pptx(file_path: str) -> str:
    """Extracts text from a PPTX file, preserving slide breaks."""
    text = ""
    try:
        prs = pptx.Presentation(file_path)
        for slide_num, slide in enumerate(prs.slides):
            slide_text = ""
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    slide_text += shape.text + "\n"
            if slide_text.strip():
                text += slide_text + "\n\n"
        return clean_text(text)
    except Exception as e:
        logger.error(f"Error parsing PPTX {file_path}: {e}")
        raise

def parse_txt(file_path: str) -> str:
    """Extracts text from a TXT file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return clean_text(f.read())
    except Exception as e:
        logger.error(f"Error parsing TXT {file_path}: {e}")
        raise

def parse_md(file_path: str) -> str:
    """
    Reads a Markdown file and applies standard cleaning.
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return clean_text(f.read())
    except Exception as e:
        logger.error(f"Error parsing MD {file_path}: {e}")
        raise

def parse_url_to_markdown(url: str) -> str:
    """
    Fetches content from a URL and converts it to basic markdown.
    (This function was missing from your provided file)
    """
    logger.info(f"--- Parsing URL: {url}")
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status() # Raise an exception for bad status codes
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Simple text extraction: find a main content area or just use body
        main_content = soup.find('main') or soup.find('article') or soup.body
        
        if not main_content:
            return ""

        # Basic conversion to markdown
        text_elements = []
        for element in main_content.find_all(['h1', 'h2', 'h3', 'p', 'li']):
            text = element.get_text(strip=True)
            if not text:
                continue
                
            if element.name == 'h1':
                text_elements.append(f"# {text}\n")
            elif element.name == 'h2':
                text_elements.append(f"## {text}\n")
            elif element.name == 'h3':
                text_elements.append(f"### {text}\n")
            elif element.name == 'li':
                text_elements.append(f"* {text}")
            elif element.name == 'p':
                text_elements.append(f"{text}\n")
        
        return clean_text("\n".join(text_elements))

    except requests.RequestException as e:
        logger.error(f"Error fetching URL {url}: {e}")
        raise       
    except Exception as e:
        logger.error(f"Error parsing HTML from {url}: {e}")     
        raise

def extract_text_standard(file_path_or_url: str, file_type: str) -> str:
    """
    Routes to the correct standard parser based on file type.
    'file_path_or_url' will contain a URL if file_type is '.url'.
    """
    logger.info(f"--- Routing to Standard Parser: {file_path_or_url}")
    if file_type == '.pdf':
        return parse_pdf(file_path_or_url)
    elif file_type == '.docx':
        return parse_docx(file_path_or_url)
    elif file_type == '.pptx':
        return parse_pptx(file_path_or_url)
    elif file_type == '.md':
        return parse_md(file_path_or_url)
    elif file_type == '.txt':
        return parse_txt(file_path_or_url)
    elif file_type == '.url': # Handle the new URL type
        return parse_url_to_markdown(file_path_or_url)
    else:
        logger.warning(f"Unsupported file type for standard parsing: {file_type}")
        return ""