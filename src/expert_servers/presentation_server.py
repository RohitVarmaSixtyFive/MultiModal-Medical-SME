import os
import sys
import json
import subprocess
import logging
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict
from glob import glob
from PIL import Image
from pathlib import Path

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)

app = FastAPI(title="Napkin AI Presentation Server")

class SlideData(BaseModel):
    title: str
    content: str

class PresentationRequest(BaseModel):
    title: str
    slides: List[SlideData]
    output_filename: str

class PresentationResponse(BaseModel):
    success: bool
    message: str
    pptx_path: str = None
    pdf_path: str = None

@app.post("/generate_presentation", response_model=PresentationResponse)
async def generate_presentation(request: PresentationRequest):
    """Generate a presentation using Napkin AI for slide images."""
    try:
        logger.info(f"Generating presentation: {request.title}")
        
        # Create output directory
        output_dir = os.path.join("data", "exports", "napkin_outputs", request.output_filename.replace('.pptx', ''))
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate title slide
        title_slide_path = generate_title_slide(
            request.title, 
            os.path.join(output_dir, "slide_0_title.png")
        )
        
        # Generate Napkin AI slides
        slide_paths = []
        # slide_paths.append(title_slide_path)
        
        for i, slide in enumerate(request.slides, 1):
            slide_path = generate_napkin_slide(
                slide.title,
                slide.content,
                os.path.join(output_dir, f"slide_{i}"),
                i
            )
            if slide_path:
                slide_paths.append(slide_path)
        
        # Create PPTX and PDF
        pptx_path = create_pptx_from_images(slide_paths, request.title, output_dir)
        pdf_path = create_pdf_from_images(slide_paths, request.title, output_dir)
        
        return PresentationResponse(
            success=True,
            message="Presentation generated successfully",
            pptx_path=pptx_path,
            pdf_path=pdf_path
        )
        
    except Exception as e:
        logger.error(f"Error generating presentation: {e}", exc_info=True)
        return PresentationResponse(
            success=False,
            message=f"Error: {str(e)}"
        )

def generate_title_slide(title: str, output_path: str) -> str:
    """Generate a simple title slide using PIL."""
    from PIL import Image, ImageDraw, ImageFont
    
    # Create image
    img_width, img_height = 1920, 1080
    img = Image.new('RGB', (img_width, img_height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    
    font = ImageFont.load_default(size=100)
    
    # Calculate text position
    bbox = draw.textbbox((0, 0), title, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    x = (img_width - text_width) // 2
    y = (img_height - text_height) // 2
    
    # Draw text
    draw.text((x, y), title, fill=(0, 0, 0), font=font)
    
    # Save image
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    img.save(output_path)
    logger.info(f"Title slide saved: {output_path}")
    
    return output_path

def generate_napkin_slide(title: str, content: str, output_dir: str, slide_number: int) -> str:
    """Generate a slide using Napkin AI CLI."""
    try:
        os.makedirs(output_dir, exist_ok=True)
        
        # Combine title and content for Napkin AI
        napkin_input = f"{title}\n\n{content}"
        
        # Run Napkin AI CLI
        napkin_cli_command = [
            "python",
            os.path.join("src", "utils", "NapkinAI-API", "main.py"),
            "generate",
            "--style", "lively-layers",
            "-f", "png",
            "-h", "1080",
            "-o", output_dir,
            napkin_input
        ]
        
        logger.info(f"Generating slide {slide_number}: {title}")
        result = subprocess.run(napkin_cli_command, capture_output=True, text=True, check=True)
        
        # Find generated image
        generated_files = glob(os.path.join(output_dir, "*.png"))
        if generated_files:
            output_path = generated_files[0]
            
            # Remove watermark (crop bottom 70px)
            with Image.open(output_path) as img:
                cropped_img = img.crop((0, 0, img.width, img.height - 70))
                cropped_img.save(output_path)
            
            logger.info(f"Slide {slide_number} generated: {output_path}")
            return output_path
        else:
            logger.warning(f"No image generated for slide {slide_number}")
            return None
            
    except subprocess.CalledProcessError as e:
        logger.error(f"Napkin AI CLI failed for slide {slide_number}: {e}")
        return None
    except Exception as e:
        logger.error(f"Error generating slide {slide_number}: {e}")
        return None

def create_pptx_from_images(image_paths: List[str], title: str, output_dir: str) -> str:
    """Create PPTX from images using python-pptx."""
    try:
        from pptx import Presentation
        from pptx.util import Inches
        
        prs = Presentation()
        
        for image_path in image_paths:
            if image_path and os.path.exists(image_path):
                slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout
                
                # Add image to slide
                left = Inches(0)
                top = Inches(0)
                width = Inches(10)
                height = Inches(7.5)
                
                slide.shapes.add_picture(image_path, left, top, width, height)
        
        # Save PPTX
        pptx_filename = f"{title.lower().replace(' ', '_')}.pptx"
        pptx_path = os.path.join("data", "exports", pptx_filename)
        os.makedirs(os.path.dirname(pptx_path), exist_ok=True)
        prs.save(pptx_path)
        
        logger.info(f"PPTX created: {pptx_path}")
        return pptx_filename
        
    except Exception as e:
        logger.error(f"Error creating PPTX: {e}", exc_info=True)
        raise

def create_pdf_from_images(image_paths: List[str], title: str, output_dir: str) -> str:
    """Create PDF from images using FPDF."""
    try:
        from fpdf import FPDF
        
        pdf = FPDF(unit="mm", format=(297, 210))  # A4 landscape
        
        for image_path in image_paths:
            if image_path and os.path.exists(image_path):
                pdf.add_page()
                
                with Image.open(image_path) as img:
                    img_width, img_height = img.size
                    
                    # Calculate scaling to fit page
                    page_width_mm = 297 - 20  # A4 width minus margins
                    page_height_mm = 210 - 20  # A4 height minus margins
                    
                    width_ratio = page_width_mm / img_width
                    height_ratio = page_height_mm / img_height
                    scale = min(width_ratio, height_ratio)
                    
                    final_width = img_width * scale
                    final_height = img_height * scale
                    
                    # Center image
                    x = (297 - final_width) / 2
                    y = (210 - final_height) / 2
                    
                    pdf.image(image_path, x=x, y=y, w=final_width, h=final_height)
        
        # Save PDF
        pdf_filename = f"{title.lower().replace(' ', '_')}_slides.pdf"
        pdf_path = os.path.join("data", "exports", pdf_filename)
        os.makedirs(os.path.dirname(pdf_path), exist_ok=True)
        pdf.output(pdf_path)
        
        logger.info(f"PDF created: {pdf_path}")
        return pdf_filename
        
    except Exception as e:
        logger.error(f"Error creating PDF: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    logger.info("Starting Napkin AI Presentation Server on port 8002...")
    uvicorn.run(app, host="0.0.0.0", port=8002)
