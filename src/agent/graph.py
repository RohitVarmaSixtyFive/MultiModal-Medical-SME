import os
import sys
import json
from typing import TypedDict, List, Literal, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables import RunnablePassthrough
import re

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import logging
try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)

try:
    from src.llm_core.models import ROUTING_LLM
    from src.agent.tools import retriever, generation_tools, format_as_markdown, generate_docx_report, generate_pptx_report, generate_pdf_report, send_email
except ImportError as e:
    logger.critical(f"Failed to import agent modules: {e}", exc_info=True)
    sys.exit(1)

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    standalone_query: str
    context: str
    image_context: str
    task_type: str
    raw_answer: str


# NODE 1: Generate Standalone Query
def node_generate_standalone_query(state: AgentState) -> dict:
    logger.info("--- Node: generate_standalone_query ---")
    query = state["messages"][-1].content
    history = state["messages"][:-1]
    
    if not history:
        logger.info("No history, query is standalone.")
        return {"standalone_query": query}

    rephrase_prompt = ChatPromptTemplate.from_messages([
        ("placeholder", "{chat_history}"),
        ("user", "{input}"),
        ("user", "Given the above conversation, generate a search query to look up in order to get information relevant to the conversation. Just return the query, what is relevant and what is asked, nothing extra.")
    ])
    chain = rephrase_prompt | ROUTING_LLM | StrOutputParser()
    standalone_query = chain.invoke({
        "input": query,
        "chat_history": history
    })
    standalone_query = f"Previous conversation: {standalone_query}, focusing on the most recent question: {query}"
    logger.info(f"Standalone query: {standalone_query}")
    return {"standalone_query": standalone_query}

# NODE 2: Router (Decides task and retrieval)
def node_agent_router(state: AgentState) -> dict:
    """Classifies intent and retrieval needs."""
    logger.info("--- Node: agent_router ---")
    
    prompt = ChatPromptTemplate.from_template(
        """
        You are an expert dispatcher. Given a user query, analyze it and return a JSON object
        with three keys:
        1. "task_type": string (one of "answer_medical_question", "generate_quiz", "generate_report", or "chat")
        2. "doc_scope": string (one of "textbooks", "case_studies", "both", or "none")
        3. "fetch_images": boolean (true if the query mentions images or is highly visual)

        User Query: {standalone_query}
        
        JSON:
        """
    )
    chain = prompt | ROUTING_LLM | JsonOutputParser()
    
    try:
        config = chain.invoke({"standalone_query": state["standalone_query"]})
        logger.info(f"Router config: {config}")
        return {
            "task_type": config.get("task_type", "chat"),
            "context": f"Doc scope: {config.get('doc_scope', 'none')}",
            "image_context": "yes" if config.get("fetch_images", False) else "no"
        }
    except Exception as e:
        logger.warning(f"Router failed: {e}. Defaulting to chat.")
        return {"task_type": "chat", "context": "Doc scope: none", "image_context": "no"}

# NODE 3: Retrieve Context (Function Call, NOT a tool)
def node_retrieve_context(state: AgentState) -> dict:
    """Retrieves text and images based on the state."""
    logger.info("--- Node: retrieve_context ---")
    query = state["standalone_query"]
    doc_scope = state["context"].replace("Doc scope: ", "") 
    fetch_images = state["image_context"] == "yes"
    
    final_context = ""
    
    if doc_scope != "none":
        logger.info(f"Retrieving text from '{doc_scope}' for: {query}")
        context_items = retriever.retrieve(query, collections_to_search=doc_scope)
        text_context = "\n\n".join([item.content for item in context_items])
        final_context += f"--- TEXT CONTEXT ---\n{text_context}\n"
    else:
        logger.info("Skipping text retrieval (doc_scope=none).")

    if fetch_images:
        logger.info(f"Retrieving images for: {query}")
        image_items = retriever.retrieve_images(query)
        image_context = "\n--- RELEVANT IMAGES ---\n"
        if not image_items:
            image_context += "No relevant images found.\n"
        else:
            for item in image_items:
                image_context += f"- Image: {item.image_path} (Caption: {item.caption})\n"
        final_context += image_context
        
    return {"context": final_context}

# NODE 4: Generation Tool Node (Runs the chosen tool)
tool_map = {tool.name: tool for tool in generation_tools}

def node_generate_answer(state: AgentState) -> dict:
    """Executes the generation tool chosen by the router."""
    logger.info("--- Node: generate_answer ---")
    task_type = state["task_type"]
    query = state["standalone_query"]
    context = state["context"]
    
    if task_type not in tool_map:
        logger.warning(f"Unknown task type: {task_type}. Defaulting to chat.")
        return {"raw_answer": "I'm sorry, I'm not sure how to handle that request."}
        
    tool_function = tool_map[task_type]
    
    try:
        raw_answer = tool_function.invoke({"query": query, "context": context})
        return {"raw_answer": raw_answer}
    except Exception as e:
        logger.error(f"Error executing generation tool {task_type}: {e}", exc_info=True)
        return {"raw_answer": "Error: Could not generate the response."}

# NODE 5: Simple Chat
def node_chat(state: AgentState) -> dict:
    logger.info("--- Node: chat ---")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Respond to the user's chat message."),
        ("placeholder", "{chat_history}"),
        ("user", "{input}")
    ])
    chain = prompt | ROUTING_LLM | StrOutputParser()
    answer = chain.invoke({
        "chat_history": state["messages"][:-1],
        "input": state["messages"][-1].content
    })
    return {"messages": [AIMessage(content=answer)]}

# NODE 6: Post-Processor Router
def node_post_processor_router(state: AgentState) -> str:
    """
    Parses the standalone_query to see if a post-processing step
    (email, docx, pptx, pdf) is required.
    """
    logger.info("--- Node: post_processor_router ---")
    query = state["standalone_query"].lower()
    
    if "email" in query:
        logger.info("Routing to: email")
        return "email"
    if "docx" in query or ".doc" in query:
        logger.info("Routing to: docx")
        return "docx"
    if "pptx" in query or "powerpoint" in query or "slide" in query:
        logger.info("Routing to: pptx")
        return "pptx"
    if "pdf" in query:
        logger.info("Routing to: pdf")
        return "pdf"
    
    logger.info("Routing to: format_answer (default)")
    return "format_answer"

# NODE 7: Format Answer (Tool Call)
def node_format_answer(state: AgentState) -> dict:
    """Formats the raw answer from the generation node."""
    logger.info("--- Node: format_answer ---")
    
    try:
        formatted_answer = format_as_markdown.invoke({"raw_content": state["raw_answer"]})
        return {"messages": [AIMessage(content=formatted_answer)]}
    except Exception as e:
        logger.error(f"Error in format_answer node: {e}", exc_info=True)
        return {"messages": [AIMessage(content=state["raw_answer"])]}


def node_save_as_docx(state: AgentState) -> dict:
    """Generates a DOCX file and returns a link."""
    logger.info("--- Node: node_save_as_docx ---")
    query = state["standalone_query"]
    content = state["raw_answer"]
    filename_base = query.replace(" ", "_")[:20] # Simple filename
    
    file_path = generate_docx_report(
        filename=f"{filename_base}_report",
        title=query,
        content=content
    )
    
    if "Error:" in file_path:
        return {"messages": [AIMessage(content=file_path)]}
        
    # Format the file path for the user
    formatted_msg = format_as_markdown(
        f"Here is your DOCX report:\n{file_path}"
    )
    return {"messages": [AIMessage(content=formatted_msg)]}

def node_save_as_pptx(state: AgentState) -> dict:
    """Generates a PPTX file and returns a link."""
    logger.info("--- Node: node_save_as_pptx ---")
    query = state["standalone_query"]
    content = state["raw_answer"]
    filename_base = query.replace(" ", "_")[:20]
    
    file_path = generate_pptx_report(
        filename=f"{filename_base}_report",
        title=query,
        content=content
    )
    
    if "Error:" in file_path:
        return {"messages": [AIMessage(content=file_path)]}

    formatted_msg = format_as_markdown(
        f"Here is your PPTX presentation:\n{file_path}"
    )
    return {"messages": [AIMessage(content=formatted_msg)]}

def node_save_as_pdf(state: AgentState) -> dict:
    """Generates a PDF file and returns a link."""
    logger.info("--- Node: node_save_as_pdf ---")
    query = state["standalone_query"]
    content = state["raw_answer"]
    filename_base = query.replace(" ", "_")[:20]
    
    file_path = generate_pdf_report(
        filename=f"{filename_base}_report",
        title=query,
        content=content
    )
    
    if "Error:" in file_path:
        return {"messages": [AIMessage(content=file_path)]}
        
    formatted_msg = format_as_markdown(
        f"Here is your PDF report:\n{file_path}"
    )
    return {"messages": [AIMessage(content=formatted_msg)]}

def node_email_report(state: AgentState) -> dict:
    """Emails the raw answer as the body."""
    logger.info("--- Node: node_email_report ---")
    query = state["standalone_query"]
    content = state["raw_answer"]
    
    # Simple email regex
    email_match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', query)
    if not email_match:
        logger.warning("No email address found in query.")
        return {"messages": [AIMessage(content="I'd be happy to email that, but I don't have an email address. Please ask again and include the email address.")]}
        
    to_email = email_match.group(0)
    subject = f"Report: {query.split('email')[0].strip()}"
    
    status = send_email(
        to_email=to_email,
        subject=subject,
        body=content
    )
    return {"messages": [AIMessage(content=status)]}

# Conditional Edges
def route_after_router(state: AgentState) -> str:
    """Decides where to go after the main router."""
    if state["task_type"] == "chat":
        return "chat"
    return "retrieve_context"

def route_after_generation(state: AgentState) -> str:
    """Decides if formatting is needed."""
    if state["task_type"] == "chat":
        return END
    return "format_answer"

def get_langgraph_agent():
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("generate_standalone_query", node_generate_standalone_query)
    workflow.add_node("agent_router", node_agent_router)
    workflow.add_node("retrieve_context", node_retrieve_context)
    workflow.add_node("generate_answer", node_generate_answer)
    workflow.add_node("chat", node_chat)
    
    # --- ADD NEW NODES ---
    workflow.add_node("post_processor_router", node_post_processor_router)
    workflow.add_node("format_answer", node_format_answer)
    workflow.add_node("save_as_docx", node_save_as_docx)
    workflow.add_node("save_as_pptx", node_save_as_pptx)
    workflow.add_node("save_as_pdf", node_save_as_pdf)
    workflow.add_node("email_report", node_email_report)
    # --- END NEW ---

    # Set Entry Point
    workflow.set_entry_point("generate_standalone_query")
    
    # --- MODIFY EDGES ---
    workflow.add_edge("generate_standalone_query", "agent_router")
    
    workflow.add_conditional_edges(
        "agent_router",
        route_after_router,
        {
            "chat": "chat",
            "retrieve_context": "retrieve_context"
        }
    )
    
    workflow.add_edge("retrieve_context", "generate_answer")
    
    # OLD: workflow.add_edge("generate_answer", "format_answer")
    # NEW: generate_answer now goes to the new router
    workflow.add_edge("generate_answer", "post_processor_router")

    # NEW: Add conditional edges from the new router
    workflow.add_conditional_edges(
        "post_processor_router",
        lambda x: x["task_type"], # We just re-use the router's decision
        {
            "format_answer": "format_answer",
            "email": "email_report",
            "docx": "save_as_docx",
            "pptx": "save_as_pptx",
            "pdf": "save_as_pdf",
        }
    )
    
    # End points
    workflow.add_edge("chat", END)
    workflow.add_edge("format_answer", END)
    workflow.add_edge("save_as_docx", END)
    workflow.add_edge("save_as_pptx", END)
    workflow.add_edge("save_as_pdf", END)
    workflow.add_edge("email_report", END)
    # --- END MODIFICATIONS ---
    
    # 5. Compile the graph with memory
    checkpointer = MemorySaver()
    logger.info("Agent compiled successfully with post-processing and checkpointer.")
    
    return workflow.compile(checkpointer=checkpointer)
