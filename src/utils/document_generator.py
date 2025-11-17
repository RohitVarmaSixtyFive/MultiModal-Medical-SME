import os
import re
import logging
import sys
import pypandoc
import httpx
import json
from markdown_pdf import MarkdownPdf, Section

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)

import dotenv
dotenv.load_dotenv()

HOST_IP = os.environ.get("HOST_IP", "localhost")

class DocumentGenerator:
    """Generates documents in various formats (DOCX, PPT, PDF)."""
    
    def __init__(self, output_dir: str = "data/exports"):
        """Initialize document generator with output directory."""
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def generate_docx(self, title: str, query: str, answer: str, filename: str) -> str:
        try:
            filepath = os.path.join(self.output_dir, filename)
            os.makedirs(os.path.dirname(filepath), exist_ok=True)

            answer = re.sub(
            f"http://{HOST_IP}:8080/static/images/",
            'data/processed/images/',
            answer)

            # Combine title, query, and answer into markdown content
            markdown_content = f"""# {title}\n\n_{query}_\n\n---\n\n{answer}\n"""

            
            pypandoc.convert_text(
                markdown_content,
                to='docx',
                format='md',
                outputfile=filepath,
                extra_args=['--standalone']
            )
            
            logger.info(f"DOCX generated: {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Error generating DOCX: {e}", exc_info=True)
            raise

    def generate_pptx(self, title: str, query: str, answer: str, filename: str) -> str:
        """Generate a PowerPoint presentation using Napkin AI server."""
        try:
            logger.info(f"Generating PPTX presentation: {title}")
            
            # Parse the structured JSON answer (comes from export_to_pptx tool)
            try:
                slides_data = json.loads(answer)
                slides = slides_data.get("slides", [])
            except json.JSONDecodeError:
                logger.error("Failed to parse slides JSON data")
                raise ValueError("Invalid slides data format")
            
            if not slides:
                logger.error("No slides found in data")
                raise ValueError("No slides data provided")
            
            # Prepare request for Napkin AI server
            napkin_slides = []
            for slide in slides:
                napkin_slides.append({
                    "title": slide.get("title", ""),
                    "content": slide.get("content", "")
                })
            
            request_data = {
                "title": title,
                "slides": napkin_slides,
                "output_filename": filename
            }
            
            # Call Napkin AI server
            with httpx.Client(timeout=300.0) as client:
                response = client.post(
                    f"http://{HOST_IP}:8002/generate_presentation",
                    json=request_data
                )
                response.raise_for_status()
                result = response.json()
            
            if not result.get("success"):
                raise Exception(f"Napkin AI server error: {result.get('message')}")
            
            pptx_filename = result.get("pptx_path").replace("data/exports/", "")
            pdf_filename = result.get("pdf_path").replace("data/exports/", "")
            
            logger.info(f"PPTX generated: {pptx_filename}")
            logger.info(f"PDF generated: {pdf_filename}")
            
            # Return both filenames for download links
            return {
                "pptx_path": pptx_filename,
                "pdf_path": pdf_filename
            }
            
        except Exception as e:
            logger.error(f"Error generating PPTX: {e}", exc_info=True)
            raise

    def generate_pdf(self, title: str, query: str, answer: str, filename: str) -> str:
        """Generate a DOCX document using markdown-pdf library."""
        try:
            filepath = os.path.join(self.output_dir, filename)
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            pdf = MarkdownPdf()
            style_css = """
            * {
                list-style-type: dashed;
            }

            ol {
                list-style-type: decimal;
            }
            """

            answer = re.sub(
            f"http://{HOST_IP}:8080/static/images/",
            'data/processed/images/',
            answer)

            
            # Combine title, query, and answer into markdown content
            markdown_content = f"""# {title}\n\n{answer}\n"""
            
            pdf.add_section(Section(markdown_content), user_css=style_css)
            pdf.save(filepath)
            
            logger.info(f"PDF generated: {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Error generating PDF: {e}", exc_info=True)
            raise


document_generator = DocumentGenerator()
