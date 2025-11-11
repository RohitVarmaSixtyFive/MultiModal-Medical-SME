import os
import sys
from typing import List, Dict, Literal, Optional
import uuid
from datetime import datetime
from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.rag_pipeline.retriever import RAGRetriever, ContextItem, ImageContextItem
from src.llm_core.models import FORMATTER_LLM, EXPERT_LLM, ROUTING_LLM
from src.utils.email_sender import email_sender
from src.utils.document_generator import document_generator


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

@tool
def answer_medical_question(query: str, context: str, image_base64: Optional[str]) -> str:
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
    if image_base64:
        logger.info("Building multimodal prompt for tool.")
        user_message = HumanMessage(content=[
            {"type": "text", "text": query},
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{image_base64}"}
        ])
    else:
        user_message = HumanMessage(content=query)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        user_message
    ])
    chain = prompt | EXPERT_LLM | StrOutputParser()
    
    try:
        return chain.invoke({"query": query, "context": context, "image_base64": image_base64})
    except Exception as e:
        logger.error(f"Error in 'answer_medical_question' tool: {e}", exc_info=True)
        return "Error: Could not generate expert answer."

@tool
def generate_quiz(query: str, context: str, image_base64: Optional[str]) -> str:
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
    if image_base64:
        logger.info("Building multimodal prompt for tool.")
        user_message = HumanMessage(content=[
            {"type": "text", "text": query},
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{image_base64}"}
        ])
    else:
        user_message = HumanMessage(content=query)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        user_message
    ])
    chain = prompt | EXPERT_LLM | StrOutputParser()

    try:
        return chain.invoke({"query": query, "context": context, "image_base64": image_base64})
    except Exception as e:
        logger.error(f"Error in 'generate_quiz' tool: {e}", exc_info=True)
        return "Error: Could not generate quiz."

@tool
def generate_report(query: str, context: str, image_base64: Optional[str]) -> str:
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
    if image_base64:
        logger.info("Building multimodal prompt for tool.")
        user_message = HumanMessage(content=[
            {"type": "text", "text": query},
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{image_base64}"}
        ])
    else:
        user_message = HumanMessage(content=query)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        user_message
    ])
    chain = prompt | EXPERT_LLM | StrOutputParser()
    
    try:
        return chain.invoke({"query": query, "context": context, "image_base64": image_base64})
    except Exception as e:
        logger.error(f"Error in 'generate_report' tool: {e}", exc_info=True)
        return "Error: Could not generate report."

@tool
def diagnosis(query: str, context: str, image_base64: Optional[str]) -> str:
    """
    Provides a possible diagnosis based on the user's query.
    Returns the raw, unformatted diagnosis.
    """
    logger.info("Tool 'diagnosis' called.")
    system_prompt = """
    You are an expert medical diagnostician. Based on the user's query and the provided context, suggest a possible diagnosis.
    Use the information in the context. 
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
    if image_base64:
        logger.info("Building multimodal prompt for tool.")
        user_message = HumanMessage(content=[
            {"type": "text", "text": query},
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{image_base64}"}
        ])
    else:
        user_message = HumanMessage(content=query)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        user_message
    ])
    chain = prompt | EXPERT_LLM | StrOutputParser()
    
    try:
        return chain.invoke({"query": query, "context": context, "image_base64": image_base64})
    except Exception as e:
        logger.error(f"Error in 'diagnosis' tool: {e}", exc_info=True)
        return "Error: Could not provide a diagnosis."

@tool
def format_as_markdown(raw_content: str, query: str) -> str:
    """
    Takes raw, unstructured text and formats it into clean, user-friendly Markdown.
    """
    logger.info("Tool 'format_as_markdown' called.")
    content_with_urls = raw_content.replace(
        LOCAL_IMAGE_PATH_PREFIX,
        f"{BASE_SERVER_URL}{STATIC_IMAGE_URL_PREFIX}"
    )

    prompt = ChatPromptTemplate.from_template(
        """
        You are an expert at formatting AI-generated text.
        Clean up the following 'Raw Content' and format it as clear, easy-to-read Markdown. The original query for the content is provided for context: {query}
        Understand the content and format it appropriately for a human reader:
        Use headings, paragraphs, and bullet points where appropriate.
        If you see image paths, format them as Markdown images ![Caption](path/to/image.png). Seamlessly merge them into the content where appropriate. Avoid keeping it at the end or as a separate section. For every image, provide a relevant caption describing the image.
        If the answer is very short, like an explaination or definition, format it as a concise paragraph without headings.
        For multiple correct options in quizzes, format them clearly line by line.
        --- RAW CONTENT ---
        {raw_content}
        """
    )
    chain = prompt | FORMATTER_LLM | StrOutputParser()
    try:
        return chain.invoke({"raw_content": content_with_urls, "query": query})
    except Exception as e:
        logger.error(f"Error in 'format_as_markdown' tool: {e}", exc_info=True)
        return f"Error: Could not format content. Raw output: {content_with_urls}"


@tool
def send_email_tool(query: str, content: str, recipient_email: str) -> str:
    """
    Send quiz or report via email to the specified recipient.
    
    Args:
        query: The original user query
        content: The quiz/report content to send (in markdown/HTML format)
        recipient_email: Email address of the recipient
        
    Returns:
        Confirmation message
    """
    logger.info(f"Sending email to {recipient_email}")
    
    # Convert markdown to HTML for better email formatting
    subject = f"PathologyGPT: {query[:50]}..."
    
    # Simple markdown to HTML conversion (you can use a library like markdown2 for better conversion)
    content = content.replace('\n', '<br>')
    html_content = f"""
    <html>
    <body>
        <h2>PathologyGPT Generated Content</h2>
        <p><strong>Query:</strong> {query}</p>
        <hr>
        <div>
            {content}
        </div>
        <hr>
        <p><em>Generated by PathologyGPT</em></p>
    </body>
    </html>
    """
    
    result = email_sender.send_email(
        recipient_email=recipient_email,
        subject=subject,
        body=html_content,
        body_type="html"
    )
    
    if result["success"]:
        return f"✓ Email sent successfully to {recipient_email}"
    else:
        return f"✗ Failed to send email: {result['message']}"

@tool
def export_to_docx(content: str, title: str = "PathologyGPT Report") -> str:
    """
    Export content to a DOCX document.
    
    Args:
        content: Markdown-formatted content to export
        title: Document title
        
    Returns:
        File path of the generated document
    """
    logger.info("Tool 'export_to_docx' called.")
    
    try:
        # Generate unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"pathology_report_{timestamp}.docx"
        
        filepath = document_generator.generate_docx(content, filename, title)
        return f"✓ DOCX document created successfully: {filepath}"
    
    except Exception as e:
        logger.error(f"Error exporting to DOCX: {e}", exc_info=True)
        return f"✗ Failed to create DOCX document: {str(e)}"


@tool
def export_to_pptx(content: str, title: str = "PathologyGPT Presentation") -> str:
    """
    Export content to a PowerPoint presentation.
    
    Args:
        content: Markdown-formatted content to export
        title: Presentation title
        
    Returns:
        File path of the generated presentation
    """
    logger.info("Tool 'export_to_pptx' called.")
    
    try:
        # Generate unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"pathology_presentation_{timestamp}.pptx"
        
        filepath = document_generator.generate_pptx(content, filename, title)
        return f"✓ PowerPoint presentation created successfully: {filepath}"
    
    except Exception as e:
        logger.error(f"Error exporting to PPTX: {e}", exc_info=True)
        return f"✗ Failed to create PowerPoint presentation: {str(e)}"


@tool
def export_to_pdf(content: str, title: str = "PathologyGPT Report") -> str:
    """
    Export content to a PDF document.
    
    Args:
        content: Markdown-formatted content to export
        title: Document title
        
    Returns:
        File path of the generated document
    """
    logger.info("Tool 'export_to_pdf' called.")
    
    try:
        # Generate unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"pathology_report_{timestamp}.pdf"
        
        filepath = document_generator.generate_pdf(content, filename, title)
        return f"✓ PDF document created successfully: {filepath}"
    
    except Exception as e:
        logger.error(f"Error exporting to PDF: {e}", exc_info=True)
        return f"✗ Failed to create PDF document: {str(e)}"

generation_tools = [answer_medical_question, generate_quiz, generate_report, diagnosis, send_email_tool]
export_tools = [export_to_docx, export_to_pptx, export_to_pdf]
all_tools = generation_tools + export_tools + [format_as_markdown]

# send_email_tool("Test Query", "This is a test email content.", "gaurav.alt29@gmail.com")  