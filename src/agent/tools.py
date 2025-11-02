import os
import sys
from typing import List, Dict, Literal
from langchain.tools import tool

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.rag_pipeline.retriever import RAGRetriever, ContextItem, ImageContextItem
import logging
try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)

# Initialize Retriever Once
try:
    retriever = RAGRetriever()
    logger.info("RAGRetriever initialized successfully for tools.")
except Exception as e:
    logger.critical(f"Failed to initialize RAGRetriever: {e}", exc_info=True)
    sys.exit(1)


@tool
def retrieve_text_context(
    query: str, 
    collections_to_search: Literal["both", "textbooks", "case_studies"] = "both"
) -> str:
    """
    Searches medical textbooks and case studies for text relevant to a query.
    Returns the full, reranked context.
    """
    logger.info(f"Tool 'retrieve_text_context' called with query: {query}")
    try:
        context_items = retriever.retrieve(query, collections_to_search)
        
        # Format context for the LLM
        if not context_items:
            return "No relevant context found."
        
        formatted_context = ""
        for i, item in enumerate(context_items):
            formatted_context += f"--- Context Source {i+1} (Source: {item.source_file}) ---\n"
            formatted_context += f"{item.content}\n\n"
        
        return formatted_context
    except Exception as e:
        logger.error(f"Error in 'retrieve_text_context' tool: {e}", exc_info=True)
        return "Error: Could not retrieve text context."

@tool
def retrieve_image_links(query: str) -> List[Dict]:
    """
    Searches the medical image database for images relevant to a query.
    Returns a list of image paths and their captions.
    """
    logger.info(f"Tool 'retrieve_image_links' called with query: {query}")
    try:
        image_items = retriever.retrieve_images(query)
        # Convert dataclass to dict for agent compatibility
        return [item.__dict__ for item in image_items]
    except Exception as e:
        logger.error(f"Error in 'retrieve_image_links' tool: {e}", exc_info=True)
        return [{"error": "Could not retrieve images."}]

all_tools = [retrieve_text_context, retrieve_image_links]