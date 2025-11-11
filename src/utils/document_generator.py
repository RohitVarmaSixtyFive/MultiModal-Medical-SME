import os
import re
from typing import Optional
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pptx import Presentation
from pptx.util import Inches as PptInches, Pt as PptPt
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, PageBreak
from reportlab.lib.enums import TA_CENTER, TA_LEFT
import markdown2
from PIL import Image
import logging

logger = logging.getLogger(__name__)

class DocumentGenerator:
    """Generates documents in various formats (DOCX, PPT, PDF)."""
    
    def __init__(self, output_dir: str = "data/exports"):
        """Initialize document generator with output directory."""
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Base server URL for image paths
        self.base_server_url = "http://localhost:8080"
        self.static_image_prefix = "/static/images/"
        self.local_image_prefix = "data/processed/images/"
    
    def _parse_markdown(self, content: str) -> list:
        """Parse markdown content into structured elements."""
        # Convert markdown to HTML first
        html = markdown2.markdown(content, extras=["tables", "fenced-code-blocks"])
        
        # Extract images
        image_pattern = r'!\[([^\]]*)\]\(([^\)]+)\)'
        images = re.findall(image_pattern, content)
        
        # Extract headings
        heading_pattern = r'^(#{1,6})\s+(.+)$'
        headings = re.findall(heading_pattern, content, re.MULTILINE)
        
        # Extract paragraphs (simplified)
        paragraphs = [p.strip() for p in content.split('\n\n') if p.strip() and not p.startswith('#') and not p.startswith('!')]
        
        return {
            'html': html,
            'images': images,
            'headings': headings,
            'paragraphs': paragraphs,
            'raw': content
        }
    
    def _resolve_image_path(self, image_url: str) -> Optional[str]:
        """Convert URL to local file path."""
        if image_url.startswith(self.base_server_url):
            # Remove server URL and static prefix
            relative_path = image_url.replace(self.base_server_url + self.static_image_prefix, "")
            local_path = os.path.join(self.local_image_prefix, relative_path)
        elif image_url.startswith(self.static_image_prefix):
            relative_path = image_url.replace(self.static_image_prefix, "")
            local_path = os.path.join(self.local_image_prefix, relative_path)
        elif image_url.startswith(self.local_image_prefix):
            local_path = image_url
        else:
            local_path = image_url
        
        if os.path.exists(local_path):
            return local_path
        else:
            logger.warning(f"Image not found: {local_path}")
            return None
    
    def generate_docx(self, content: str, filename: str, title: str = "PathologyGPT Report") -> str:
        """Generate a DOCX document."""
        try:
            doc = Document()
            
            # Add title
            title_para = doc.add_heading(title, 0)
            title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            
            # Parse content
            parsed = self._parse_markdown(content)
            
            # Process content line by line
            lines = content.split('\n')
            i = 0
            while i < len(lines):
                line = lines[i].strip()
                
                if not line:
                    i += 1
                    continue
                
                # Handle headings
                if line.startswith('#'):
                    level = len(line) - len(line.lstrip('#'))
                    text = line.lstrip('#').strip()
                    doc.add_heading(text, level)
                
                # Handle images
                elif line.startswith('!['):
                    match = re.search(r'!\[([^\]]*)\]\(([^\)]+)\)', line)
                    if match:
                        caption = match.group(1)
                        image_url = match.group(2)
                        image_path = self._resolve_image_path(image_url)
                        
                        if image_path:
                            try:
                                # Add image
                                doc.add_picture(image_path, width=Inches(5))
                                # Add caption
                                if caption:
                                    caption_para = doc.add_paragraph(caption)
                                    caption_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                                    caption_para.runs[0].italic = True
                                    caption_para.runs[0].font.size = Pt(10)
                            except Exception as e:
                                logger.warning(f"Could not add image {image_path}: {e}")
                                doc.add_paragraph(f"[Image: {caption or image_url}]")
                
                # Handle bullet points
                elif line.startswith('- ') or line.startswith('* '):
                    text = line[2:].strip()
                    doc.add_paragraph(text, style='List Bullet')
                
                # Handle numbered lists
                elif re.match(r'^\d+\.', line):
                    text = re.sub(r'^\d+\.\s*', '', line)
                    doc.add_paragraph(text, style='List Number')
                
                # Handle regular paragraphs
                else:
                    # Check if it's bold or italic
                    para = doc.add_paragraph()
                    self._add_formatted_text(para, line)
                
                i += 1
            
            # Save document
            filepath = os.path.join(self.output_dir, filename)
            doc.save(filepath)
            logger.info(f"DOCX generated: {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Error generating DOCX: {e}", exc_info=True)
            raise
    
    def _add_formatted_text(self, paragraph, text: str):
        """Add formatted text to paragraph (handle bold, italic)."""
        # Simple formatting handler
        parts = re.split(r'(\*\*.*?\*\*|\*.*?\*|__.*?__|_.*?_)', text)
        
        for part in parts:
            if not part:
                continue
            
            if part.startswith('**') and part.endswith('**'):
                run = paragraph.add_run(part[2:-2])
                run.bold = True
            elif part.startswith('*') and part.endswith('*'):
                run = paragraph.add_run(part[1:-1])
                run.italic = True
            else:
                paragraph.add_run(part)
    
    def generate_pptx(self, content: str, filename: str, title: str = "PathologyGPT Presentation") -> str:
        """Generate a PowerPoint presentation."""
        try:
            prs = Presentation()
            prs.slide_width = PptInches(10)
            prs.slide_height = PptInches(7.5)
            
            # Title slide
            title_slide_layout = prs.slide_layouts[0]
            slide = prs.slides.add_slide(title_slide_layout)
            slide.shapes.title.text = title
            slide.placeholders[1].text = "Generated by PathologyGPT"
            
            # Parse content
            lines = content.split('\n')
            current_slide = None
            current_content = []
            
            for line in lines:
                line = line.strip()
                
                if not line:
                    continue
                
                # New slide for each H1 or H2
                if line.startswith('# ') or line.startswith('## '):
                    # Save previous slide content
                    if current_slide and current_content:
                        self._add_content_to_slide(current_slide, current_content)
                    
                    # Create new slide
                    bullet_slide_layout = prs.slide_layouts[1]
                    current_slide = prs.slides.add_slide(bullet_slide_layout)
                    current_slide.shapes.title.text = line.lstrip('#').strip()
                    current_content = []
                
                # Handle images
                elif line.startswith('!['):
                    match = re.search(r'!\[([^\]]*)\]\(([^\)]+)\)', line)
                    if match:
                        caption = match.group(1)
                        image_url = match.group(2)
                        image_path = self._resolve_image_path(image_url)
                        
                        if image_path:
                            current_content.append(('image', image_path, caption))
                
                # Handle bullet points
                elif line.startswith('- ') or line.startswith('* '):
                    text = line[2:].strip()
                    current_content.append(('bullet', text))
                
                # Handle regular text
                elif line and not line.startswith('#'):
                    current_content.append(('text', line))
            
            # Add last slide content
            if current_slide and current_content:
                self._add_content_to_slide(current_slide, current_content)
            
            # Save presentation
            filepath = os.path.join(self.output_dir, filename)
            prs.save(filepath)
            logger.info(f"PPTX generated: {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Error generating PPTX: {e}", exc_info=True)
            raise
    
    def _add_content_to_slide(self, slide, content_items):
        """Add content items to a PowerPoint slide."""
        try:
            text_frame = slide.placeholders[1].text_frame
            text_frame.clear()
            
            for item in content_items:
                if item[0] == 'bullet':
                    p = text_frame.add_paragraph()
                    p.text = item[1]
                    p.level = 0
                
                elif item[0] == 'text':
                    p = text_frame.add_paragraph()
                    p.text = item[1]
                    p.level = 0
                
                elif item[0] == 'image':
                    image_path, caption = item[1], item[2]
                    try:
                        left = PptInches(1)
                        top = PptInches(3)
                        pic = slide.shapes.add_picture(image_path, left, top, width=PptInches(4))
                    except Exception as e:
                        logger.warning(f"Could not add image to slide: {e}")
        
        except Exception as e:
            logger.warning(f"Error adding content to slide: {e}")
    
    def generate_pdf(self, content: str, filename: str, title: str = "PathologyGPT Report") -> str:
        """Generate a PDF document."""
        try:
            filepath = os.path.join(self.output_dir, filename)
            doc = SimpleDocTemplate(filepath, pagesize=letter)
            story = []
            styles = getSampleStyleSheet()
            
            # Custom styles
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=24,
                textColor=RGBColor(0, 51, 102),
                spaceAfter=30,
                alignment=TA_CENTER
            )
            
            heading_style = ParagraphStyle(
                'CustomHeading',
                parent=styles['Heading2'],
                fontSize=16,
                textColor=RGBColor(0, 51, 102),
                spaceAfter=12,
                spaceBefore=12
            )
            
            # Add title
            story.append(Paragraph(title, title_style))
            story.append(Spacer(1, 0.2*inch))
            
            # Parse and add content
            lines = content.split('\n')
            
            for line in lines:
                line = line.strip()
                
                if not line:
                    story.append(Spacer(1, 0.1*inch))
                    continue
                
                # Handle headings
                if line.startswith('# '):
                    text = line[2:].strip()
                    story.append(Paragraph(text, title_style))
                    story.append(Spacer(1, 0.1*inch))
                
                elif line.startswith('## '):
                    text = line[3:].strip()
                    story.append(Paragraph(text, heading_style))
                    story.append(Spacer(1, 0.1*inch))
                
                # Handle images
                elif line.startswith('!['):
                    match = re.search(r'!\[([^\]]*)\]\(([^\)]+)\)', line)
                    if match:
                        caption = match.group(1)
                        image_url = match.group(2)
                        image_path = self._resolve_image_path(image_url)
                        
                        if image_path:
                            try:
                                # Add image
                                img = RLImage(image_path, width=4*inch, height=3*inch, kind='proportional')
                                story.append(img)
                                
                                # Add caption
                                if caption:
                                    caption_style = ParagraphStyle(
                                        'Caption',
                                        parent=styles['Normal'],
                                        fontSize=10,
                                        italic=True,
                                        alignment=TA_CENTER
                                    )
                                    story.append(Paragraph(caption, caption_style))
                                
                                story.append(Spacer(1, 0.2*inch))
                            except Exception as e:
                                logger.warning(f"Could not add image {image_path}: {e}")
                                story.append(Paragraph(f"[Image: {caption or image_url}]", styles['Normal']))
                
                # Handle bullet points
                elif line.startswith('- ') or line.startswith('* '):
                    text = line[2:].strip()
                    bullet_style = ParagraphStyle(
                        'Bullet',
                        parent=styles['Normal'],
                        leftIndent=20,
                        bulletIndent=10,
                        bulletText='•'
                    )
                    story.append(Paragraph(f"• {text}", bullet_style))
                
                # Handle regular paragraphs
                else:
                    # Simple bold/italic handling
                    text = line.replace('**', '<b>').replace('**', '</b>')
                    text = text.replace('*', '<i>').replace('*', '</i>')
                    story.append(Paragraph(text, styles['Normal']))
                    story.append(Spacer(1, 0.1*inch))
            
            # Build PDF
            doc.build(story)
            logger.info(f"PDF generated: {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Error generating PDF: {e}", exc_info=True)
            raise

# Global instance
document_generator = DocumentGenerator()