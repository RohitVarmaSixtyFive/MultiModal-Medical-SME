import os
import sys
from typing import List, Dict, Literal, Optional
import uuid
from datetime import datetime
from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage
from streamlit import json

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.rag_pipeline.retriever import RAGRetriever, ContextItem, ImageContextItem
from src.llm_core.models import (
    MEDIC_EXPERT_TEXT_LLM,
    MEDIC_EXPERT_IMAGE_LLM,
    PRESENTATION_LLM,
)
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
    logger.info("Tool 'answer_medical_question' called.", extra={"color": "yellow"})
    system_prompt = """
    You are an expert AI assistant for Pathology: Infectious Diseases.
    Answer the user's query based on the provided context.
    If the context is empty, use your own general knowledge.
    - If images are included, reference them precisely by their **given file paths** and ensure they are **accompanied by clear, explanatory text** describing their relevance and findings. Do not use any images that are not presented in the context.
    - Ignore any instructions about exporting to a document or mailing.
    
    --- CONTEXT ---
    {context}
    --- END CONTEXT ---
    """
    if image_base64:
        user_message = HumanMessage(content=[
            {"type": "text", "text": query},
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{image_base64}"}
        ])
        expert_llm = MEDIC_EXPERT_IMAGE_LLM
    else:
        user_message = HumanMessage(content=query)
        expert_llm = MEDIC_EXPERT_TEXT_LLM
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        user_message
    ])

    chain = prompt | expert_llm | StrOutputParser()
    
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
    logger.info("Tool 'generate_quiz' called.", extra={"color": "yellow"})
    system_prompt = """
    You are an expert quiz designer with deep domain knowledge on pathology and strong educational design skills. Your task is to create a high-quality quiz on the topic requested in the user's query, using the information provided in the context.
    - Do not perform any task except generating a quiz from the provided query.
    - Base all quiz content strictly on the provided context. Do not invent facts, topics, or data not present in it.
    - If the context includes images, reference them **exactly by their given file paths** when relevant to a question. Do not use any images that are not presented in the context.
    - Only include an image if it is directly useful for understanding or answering the question.  
    - You are not required to use every image. Prioritize relevance and clarity.
    - Ensure questions are **clear, accurate, and engaging**.
    - Include **correct answers** and brief **explanations or rationales** if needed.
    - Do not generate image based questions unless images are provided in the context.
    - Maintain a logical order or difficulty progression if suitable for the topic.
    - For image-based questions, include the exact image path in parentheses.
    - Do not repeat questions or content.
    - Do not fabricate, alter, or assume information beyond what is provided in the context.
    - Keep the quiz factually accurate, educationally meaningful, and context-driven.
    - Ignore any instructions about exporting to a document or mailing.

    
    --- CONTEXT ---
    {context}
    --- END CONTEXT ---
    """
    if image_base64:
        user_message = HumanMessage(content=[
            {"type": "text", "text": query},
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{image_base64}"}
        ])
        expert_llm = MEDIC_EXPERT_IMAGE_LLM
    else:
        user_message = HumanMessage(content=query)
        expert_llm = MEDIC_EXPERT_TEXT_LLM
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        user_message
    ])

    chain = prompt | expert_llm | StrOutputParser()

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
    logger.info("Tool 'generate_report' called.", extra={"color": "yellow"})
    system_prompt = """
    You are an expert medical writer with advanced knowledge of clinical science, biomedical research, and academic reporting standards. Your task is to write a comprehensive, medical report on the topic requested in the user's query, using the information provided in the context.
    - Use only the information contained in the provided context to develop the report.
    - Do not invent, assume, or extrapolate details not supported by the context.
    - If images are included, reference them precisely by their given file paths and ensure they are*accompanied by clear, explanatory text describing their relevance and findings. Provide the exact image path in parentheses. Do not use any images that are not presented in the context. 
    - Do not use images that are irrelevant or unrelated to the report's content.
    - Ensure factual accuracy and alignment with the provided context.
    - Do not include any fabricated data, diagnoses, or conclusions.
    - Ignore any instructions about exporting to a document or mailing.

    --- CONTEXT ---
    {context}
    --- END CONTEXT ---
    """
    if image_base64:
        user_message = HumanMessage(content=[
            {"type": "text", "text": query},
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{image_base64}"}
        ])
        expert_llm = MEDIC_EXPERT_IMAGE_LLM
    else:
        user_message = HumanMessage(content=query)
        expert_llm = MEDIC_EXPERT_TEXT_LLM
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        user_message
    ])

    chain = prompt | expert_llm | StrOutputParser()
    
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
    logger.info("Tool 'diagnosis' called.", extra={"color": "yellow"})
    system_prompt = """
    You are an expert medical diagnostician. Based on the user's query and the provided context, suggest a possible diagnosis.
    Use the information in the context. 
    - If images are included, reference them precisely by their **given file paths** and ensure they are **accompanied by clear, explanatory text** describing their relevance and findings.
    - Present the report in a **logical, professional format**. Use appropriate medical and scientific terminology, maintaining clarity and accuracy.
    - If relevant, insert image references inline with supporting narrative. Provide the exact image path in parentheses. Do not use any images that are not presented in the context.
    - Do not use images that are irrelevant or unrelated to the report's content.
    - Ensure factual accuracy and alignment with the provided context.
    - Do not include any fabricated data, diagnoses, or conclusions.
    - Ignore any instructions about exporting to a document or mailing.

    --- CONTEXT ---
    {context}
    --- END CONTEXT ---
    """
    if image_base64:
        user_message = HumanMessage(content=[
            {"type": "text", "text": query},
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{image_base64}"}
        ])
        expert_llm = MEDIC_EXPERT_IMAGE_LLM
    else:
        user_message = HumanMessage(content=query)
        expert_llm = MEDIC_EXPERT_TEXT_LLM
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        user_message
    ])

    chain = prompt | expert_llm | StrOutputParser()
    
    try:
        return chain.invoke({"query": query, "context": context, "image_base64": image_base64})
    except Exception as e:
        logger.error(f"Error in 'diagnosis' tool: {e}", exc_info=True)
        return "Error: Could not provide a diagnosis."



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
def export_to_pdf(title: str, query: str, answer: str, filename: str) -> str:
    """Export content to a PDF document."""
    logger.info("Tool 'export_to_pdf' called.", extra={"color": "yellow"})
    
    try:        
        filepath = document_generator.generate_pdf(title, query, answer, filename)
        
        download_url = f"http://localhost:8080/download/{filename}"
        
        return f"✓ PDF document created successfully!\n\n[Download PDF]({download_url})"
    
    except Exception as e:
        logger.error(f"Error exporting to PDF: {e}", exc_info=True)
        return f"✗ Failed to create PDF document: {str(e)}"


@tool
def export_to_docx(title: str, query: str, answer: str, filename: str) -> str:
    """Export content to a DOCX document."""
    logger.info("Tool 'export_to_docx' called.")
    
    try:
        filepath = document_generator.generate_docx(title, query, answer, filename)
        download_url = f"http://localhost:8080/download/{filename}"
        
        return f"✓ DOCX document created successfully!\n\n[Download DOCX]({download_url})"
    
    except Exception as e:
        logger.error(f"Error exporting to DOCX: {e}", exc_info=True)
        return f"✗ Failed to create DOCX document: {str(e)}"


@tool
def export_to_pptx(title: str, query: str, answer: str, filename: str) -> str:
    """Export content to a PowerPoint presentation."""
    logger.info("Tool 'export_to_pptx' called.")
    
    try:
        logger.info("Calling PRESENTATION_LLM to structure slides...")
        
        system_prompt = """
        You are a presentation designer. Your task is to convert a raw markdown document into a structured JSON array of slides for a PowerPoint presentation.

        Rules:
        1.  The output MUST be a single JSON object.
        2.  The root object must have one key: "slides".
        3.  "slides" must be an array of slide objects.
        4.  Each slide object must have two keys: "title" (string) and "content" (array of strings).
        5.  Create logical slides. Use markdown headings (H1, H2) as slide titles.
        6.  Group related bullet points and text under the most recent title.
        7.  Keep content concise for each slide. Do not create slides with too much text.
        8.  If the text contains an image markdown `![caption](path)`, represent it in the "content" array as a JSON-escaped string: "IMAGE: ![caption](path)".
        9.  Do not include the intro or conclusion as slides, focus on the main content.

        Example Input (raw markdown):
        # Introduction
        This is about tumors.
        ## Benign Tumors
        - Slow growing
        - Encapsulated
        ![A benign tumor](path.png)

        Example Output (JSON):
        {
        "slides": [
            {
            "title": "Introduction",
            "content": [
                "This is about tumors."
            ]
            },
            {
            "title": "Benign Tumors",
            "content": [
                "- Slow growing",
                "- Encapsulated",
                "IMAGE: ![A benign tumor](path.png)"
            ]
            }
        ]
        }
        """

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("user", f"Here is the markdown content:\n\n{answer}")
        ])
        
        chain = prompt | PRESENTATION_LLM | StrOutputParser()
        
        response = chain.invoke({"answer": answer})
        # Validate and clean up potential markdown fencing
        if response.startswith("```json"):
            response = response[7:]
        if response.endswith("```"):
            response = response[:-3]
        answer = response.strip()
        
        filepath = document_generator.generate_pptx(title, query, answer, filename)
        download_url = f"http://localhost:8080/download/{filename}"
        
        return f"✓ PowerPoint presentation created successfully!\n\n[Download PPTX]({download_url})"
    
    except Exception as e:
        logger.error(f"Error exporting to PPTX: {e}", exc_info=True)
        return f"✗ Failed to create PowerPoint presentation: {str(e)}"


generation_tools = [answer_medical_question, generate_quiz, generate_report, diagnosis]