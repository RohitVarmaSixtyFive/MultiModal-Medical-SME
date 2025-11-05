import os
import sys
from typing import List, Dict, Literal
from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import docx
from pptx import Presentation
from pptx.util import Inches
from fpdf import FPDF
import smtplib
from email.message import EmailMessage
from email.utils import formataddr

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.rag_pipeline.retriever import RAGRetriever, ContextItem, ImageContextItem
from src.llm_core.models import FORMATTER_LLM, EXPERT_LLM, ROUTING_LLM

import logging
try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)

try:
    retriever = RAGRetriever()
    logger.info("RAGRetriever initialized successfully for tools.")
except Exception as e:
    logger.critical(f"Failed to initialize RAGRetriever: {e}", exc_info=True)
    sys.exit(1)

BASE_SERVER_URL = "http://localhost:8080"
LOCAL_IMAGE_PATH_PREFIX = "data/processed/images/"
STATIC_IMAGE_URL_PREFIX = "/static/images/"

REPORTS_DIR = os.path.join(project_root, "data", "reports")
STATIC_REPORTS_URL = "/static/reports/"
os.makedirs(REPORTS_DIR, exist_ok=True)

@tool
def answer_medical_question(query: str, context: str) -> str:
    """
    Answers a general medical, diagnostic, or pathology question.
    Returns the raw, unformatted answer.
    """
    logger.info("Tool 'answer_medical_question' called.")
    system_prompt = """
    You are an expert AI assistant for Pathology: Infectious Diseases.
    Answer the user's query based on the provided context.
    If the context is empty, use your own general knowledge.
    
    --- CONTEXT ---
    {context}
    --- END CONTEXT ---
    """
    prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("user", "{query}")])
    chain = prompt | EXPERT_LLM | StrOutputParser()
    
    try:
        return chain.invoke({"query": query, "context": context})
    except Exception as e:
        logger.error(f"Error in 'answer_medical_question' tool: {e}", exc_info=True)
        return "Error: Could not generate expert answer."

@tool
def generate_quiz(query: str, context: str) -> str:
    """
    Generates a quiz based on the user's query.
    Returns the raw, unformatted quiz.
    """
    logger.info("Tool 'generate_quiz' called.")
    system_prompt = """
    You are an expert quiz designer with deep domain knowledge on pathology and strong educational design skills. Your task is to create a high-quality quiz on the topic requested in the user's query, using the information provided in the context.
    - Base all quiz content strictly on the provided context. Do not invent facts, topics, or data not present in it.
    - If the context includes images, reference them **exactly by their given file paths** when relevant to a question.
    - Only include an image if it is directly useful for understanding or answering the question.  
    - You are not required to use every image. Prioritize relevance and clarity.
    - Ensure questions are **clear, accurate, and engaging**.
    - Include **correct answers** and brief **explanations or rationales** if needed.
    - Maintain a logical order or difficulty progression if suitable for the topic.
    - For image-based questions, include the exact image path in parentheses, e.g.:  
        *"Refer to image: `/images/plant_cell.png`"*
    - Do not fabricate, alter, or assume information beyond what is provided in the context.
    - Keep the quiz factually accurate, educationally meaningful, and context-driven.

    
    --- CONTEXT ---
    {context}
    --- END CONTEXT ---
    """
    prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("user", "{query}")])
    chain = prompt | EXPERT_LLM | StrOutputParser()

    try:
        return chain.invoke({"query": query, "context": context})
    except Exception as e:
        logger.error(f"Error in 'generate_quiz' tool: {e}", exc_info=True)
        return "Error: Could not generate quiz."

@tool
def generate_report(query: str, context: str) -> str:
    """
    Generates a detailed report based on the user's query.
    Returns the raw, unformatted report.
    """
    logger.info("Tool 'generate_report' called.")
    system_prompt = """
    You are an expert medical writer with advanced knowledge of clinical science, biomedical research, and academic reporting standards. Your task is to write a **comprehensive, well-structured medical report** on the topic requested in the user's query, using the information provided in the context.
    - Use only the information contained in the provided context to develop the report.
    - Do not invent, assume, or extrapolate details not supported by the context.
    - If images are included, reference them precisely by their **given file paths** and ensure they are **accompanied by clear, explanatory text** describing their relevance and findings.
    - Present the report in a **logical, professional format**. Use appropriate medical and scientific terminology, maintaining clarity and accuracy.
    - If relevant, insert image references inline with supporting narrative, e.g.:  
        *“As shown in image: `/images/chest_xray_01.png`, the right lower lobe demonstrates consolidation consistent with pneumonia.”*
    - Do not use images that are irrelevant or unrelated to the report's content.
    - Ensure factual accuracy and alignment with the provided context.
    - Do not include any fabricated data, diagnoses, or conclusions.
    
    --- CONTEXT ---
    {context}
    --- END CONTEXT ---
    """
    prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("user", "{query}")])
    chain = prompt | EXPERT_LLM | StrOutputParser()
    
    try:
        return chain.invoke({"query": query, "context": context})
    except Exception as e:
        logger.error(f"Error in 'generate_report' tool: {e}", exc_info=True)
        return "Error: Could not generate report."

@tool
def format_as_markdown(raw_content: str) -> str:
    """
    Takes raw, unstructured text and formats it into clean, user-friendly Markdown.
    """
    logger.info("Tool 'format_as_markdown' called.")
    content_with_urls = raw_content.replace(
        LOCAL_IMAGE_PATH_PREFIX,
        f"{BASE_SERVER_URL}{STATIC_IMAGE_URL_PREFIX}"
    )

    content_with_urls = content_with_urls.replace(
        REPORTS_DIR,
        f"{BASE_SERVER_URL}{STATIC_REPORTS_URL.rstrip('/')}"
    )

    prompt = ChatPromptTemplate.from_template(
        """
        You are an expert at formatting AI-generated text.
        Clean up the following 'Raw Content' and format it as clear, easy-to-read Markdown.
        Use headings, paragraphs, and bullet points where appropriate.
        If you see image paths, format them as Markdown images ![Caption](path/to/image.png). Seamlessly merge them into the content where appropriate. Avoid keeping it at the end or as a separate section.
        If the answer is very short, like an explaination or definition, format it as a concise paragraph without headings.
        For multiple correct options in quizzes, format them clearly line by line.
        If you see file paths to reports (e.g., .../report.pdf), format them as a link.
        --- RAW CONTENT ---
        {raw_content}
        """
    )
    chain = prompt | FORMATTER_LLM | StrOutputParser()
    try:
        return chain.invoke({"raw_content": content_with_urls})
    except Exception as e:
        logger.error(f"Error in 'format_as_markdown' tool: {e}", exc_info=True)
        return f"Error: Could not format content. Raw output: {content_with_urls}"

@tool
def generate_docx_report(filename: str, title: str, content: str) -> str:
    """
    Generates a .docx file from the given content.
    Returns the path to the saved file.
    """
    logger.info(f"Tool 'generate_docx_report' called for: {filename}")
    try:
        doc = docx.Document()
        doc.add_heading(title, 0)
        
        # Add paragraphs, preserving line breaks
        for para in content.split('\n'):
            if para.strip(): # Avoid adding empty paragraphs
                doc.add_paragraph(para)
        
        save_path = os.path.join(REPORTS_DIR, f"{filename}.docx")
        doc.save(save_path)
        logger.info(f"DOCX report saved to: {save_path}")
        return save_path
    except Exception as e:
        logger.error(f"Error generating DOCX: {e}", exc_info=True)
        return f"Error: Could not generate DOCX file."

@tool
def generate_pptx_report(filename: str, title: str, content: str) -> str:
    """
    Generates a .pptx file from the given content.
    Returns the path to the saved file.
    """
    logger.info(f"Tool 'generate_pptx_report' called for: {filename}")
    try:
        prs = Presentation()
        # Title slide
        title_slide_layout = prs.slide_layouts[0]
        slide = prs.slides.add_slide(title_slide_layout)
        title_box = slide.shapes.title
        title_box.text = title

        # Content slide
        content_slide_layout = prs.slide_layouts[1]
        slide = prs.slides.add_slide(content_slide_layout)
        slide.shapes.title.text = "Report Content"
        body_shape = slide.shapes.placeholders[1]
        
        tf = body_shape.text_frame
        tf.text = content
        
        save_path = os.path.join(REPORTS_DIR, f"{filename}.pptx")
        prs.save(save_path)
        logger.info(f"PPTX report saved to: {save_path}")
        return save_path
    except Exception as e:
        logger.error(f"Error generating PPTX: {e}", exc_info=True)
        return f"Error: Could not generate PPTX file."

@tool
def generate_pdf_report(filename: str, title: str, content: str) -> str:
    """
    Generates a .pdf file from the given content.
    Returns the path to the saved file.
    """
    logger.info(f"Tool 'generate_pdf_report' called for: {filename}")
    try:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        
        # Add title
        pdf.set_font("Arial", 'B', 16)
        pdf.cell(0, 10, title, ln=True, align='C')
        
        # Add content
        pdf.set_font("Arial", size=12)
        pdf.multi_cell(0, 10, content)
        
        save_path = os.path.join(REPORTS_DIR, f"{filename}.pdf")
        pdf.output(save_path)
        logger.info(f"PDF report saved to: {save_path}")
        return save_path
    except Exception as e:
        logger.error(f"Error generating PDF: {e}", exc_info=True)
        return f"Error: Could not generate PDF file."

@tool
def send_email(to_email: str, subject: str, body: str, attachment_path: str = None) -> str:
    """
    Sends an email to a specified recipient.
    Can optionally include one attachment.
    """
    logger.info(f"Tool 'send_email' called for: {to_email}")
    
    SMTP_SERVER = os.environ.get("SMTP_SERVER") # e.g., "smtp.gmail.com"
    SMTP_PORT = int(os.environ.get("SMTP_PORT", 587))
    EMAIL_USER = os.environ.get("EMAIL_USER")   # Your email address
    EMAIL_PASS = os.environ.get("EMAIL_PASS")   # Your email password or app password
    
    if not all([SMTP_SERVER, SMTP_PORT, EMAIL_USER, EMAIL_PASS]):
        logger.error("Email environment variables (SMTP_SERVER, SMTP_PORT, EMAIL_USER, EMAIL_PASS) are not set.")
        return "Error: Email service is not configured."

    try:
        msg = EmailMessage()
        msg['Subject'] = subject
        msg['From'] = formataddr(("Pathology SME Agent", EMAIL_USER))
        msg['To'] = to_email
        msg.set_content(body)

        if attachment_path and os.path.exists(attachment_path):
            logger.info(f"Attaching file: {attachment_path}")
            with open(attachment_path, 'rb') as f:
                file_data = f.read()
                file_name = os.path.basename(attachment_path)
            msg.add_attachment(file_data, maintype='application', subtype='octet-stream', filename=file_name)

        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
            server.starttls()
            server.login(EMAIL_USER, EMAIL_PASS)
            server.send_message(msg)
        
        logger.info("Email sent successfully.")
        return f"Email successfully sent to {to_email}."
        
    except Exception as e:
        logger.error(f"Error sending email: {e}", exc_info=True)
        return f"Error: Could not send email."
    
generation_tools = [answer_medical_question, generate_quiz, generate_report]

post_processing_tools = [
    format_as_markdown,
    generate_docx_report,
    generate_pptx_report,
    generate_pdf_report,
    send_email
]

all_tools = generation_tools + post_processing_tools