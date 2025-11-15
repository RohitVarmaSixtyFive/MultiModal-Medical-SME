import os
import re
import logging
import sys
import pypandoc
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

class DocumentGenerator:
    """Generates documents in various formats (DOCX, PPT, PDF)."""
    
    def __init__(self, output_dir: str = "data/exports"):
        """Initialize document generator with output directory."""
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def generate_docx(self, title: str, query: str, answer: str, filename: str) -> str:
        try:
            filepath = os.path.join(self.output_dir, filename)

            answer = re.sub(
            "http://localhost:8080/static/images/",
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
        """Generate a PowerPoint presentation."""
        pass

    def generate_pdf(self, title: str, query: str, answer: str, filename: str) -> str:
        """Generate a DOCX document using markdown-pdf library."""
        try:
            filepath = os.path.join(self.output_dir, filename)
            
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
            "http://localhost:8080/static/images/",
            'data/processed/images/',
            answer)

            
            # Combine title, query, and answer into markdown content
            markdown_content = f"""# {title}\n\n_{query}_\n\n---\n\n{answer}\n"""
            
            pdf.add_section(Section(markdown_content), user_css=style_css)
            pdf.save(filepath)
            
            logger.info(f"PDF generated: {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Error generating PDF: {e}", exc_info=True)
            raise


document_generator = DocumentGenerator()
