import os
import sys
import json
from typing import TypedDict, List, Literal, Annotated, Optional
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables import RunnablePassthrough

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
    from src.agent.tools import retriever, generation_tools, format_as_markdown, export_to_docx, export_to_pptx, export_to_pdf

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
    image_base64: Optional[str]
    recipient_email: Optional[str]  
    needs_email: bool  
    export_format: Optional[str]
    needs_export: bool
    


# NODE 1: Generate Standalone Query
def node_generate_standalone_query(state: AgentState) -> dict:
    logger.info("Node: generate_standalone_query", extra={"color": "yellow"})
    query = state["messages"][-1].content[0]['text']
    history = state["messages"][:-1]
    
    # Keep history as a list (empty or with messages)
    # if not history:
    #     history = "No previous conversation."

    rephrase_prompt = ChatPromptTemplate.from_messages([
        ("placeholder", "{chat_history}"),
        ("user", "{input}"),
        ("user", "Given the above conversation, generate a search query to look up in order to get information relevant to the conversation. Just return the query, what is relevant and what is asked, nothing extra. Ignore references to attached images. Just assume that images are present where mentioned.")
    ])
    chain = rephrase_prompt | ROUTING_LLM | StrOutputParser()
    standalone_query = chain.invoke({
        "input": query,
        "chat_history": history
    })

    # standalone_query = f"Previous conversation: {standalone_query[0]['text']}, focusing on the most recent question: {query}"
    # logger.info(f"Standalone query: {standalone_query[0]['text']}")

    standalone_query = f"Previous conversation: {standalone_query}, focusing on the most recent question: {query}"
    logger.info(f"Standalone query: {standalone_query}")
    return {"standalone_query": standalone_query}

# NODE 2: Router (Decides task and retrieval)
def node_agent_router(state: AgentState) -> dict:
    """Classifies intent and retrieval needs."""
    logger.info("Node: agent_router", extra={"color": "yellow"})
    
    prompt = ChatPromptTemplate.from_template(
        """
        You are an expert dispatcher. Given a user query, analyze it and return a JSON object
        with three keys:
        1. "task_type": string (one of "answer_medical_question", "generate_quiz", "generate_report", "diagnosis", or "chat") indicating the type of task to perform. If the query is not related to the medical domain, choose "chat".
        2. "doc_scope": string (one of "textbooks", "case_studies", "both", or "none") indicating the source of documents to retrieve context from. Generally for reports and quizzes use "textbooks", for diagnosis use "case_studies", for general medical questions use "both", and for casual chat use "none".
        3. "fetch_images": boolean (true if the query would benifit from image context, false otherwise)
        4. "needs_email": boolean (true if user wants to send/email the content, false otherwise)
        5. "recipient_email": string or null (extract email address to whom the email has to be sent if mentioned , otherwise null)
        6. "needs_export": boolean (true if user wants to export/download the content as a file, false otherwise)
        7. "export_format": string or null (one of "docx", "pptx", "pdf" if export is requested, otherwise null)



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
            "image_context": "yes" if config.get("fetch_images", False) else "no",
            "needs_email": config.get("needs_email", False),
            "recipient_email": config.get("recipient_email", None),
            "needs_export": config.get("needs_export", False),
            "export_format": config.get("export_format", None)
        }
    except Exception as e:
        logger.warning(f"Router failed: {e}. Defaulting to chat.")
        return {"task_type": "chat", "context": "Doc scope: none", "image_context": "no", "needs_email": False,
            "recipient_email": None,
            "needs_export": False,
            "export_format": None
                }

# NODE 3: Retrieve Context (Function Call, NOT a tool)
def node_retrieve_context(state: AgentState) -> dict:
    """Retrieves text and images based on the state."""
    logger.info("Node: retrieve_context", extra={"color": "yellow"})
    query = state["standalone_query"]
    doc_scope = state["context"].replace("Doc scope: ", "") 
    fetch_images = state["image_context"] == "yes"
    if state.get("image_base64", None):
        fetch_images = False
    
    final_context = ""
    
    if doc_scope != "none":
        logger.info(f"Retrieving context from '{doc_scope}'")
        context_items = retriever.retrieve(query, collections_to_search=doc_scope)
        text_context = "\n\n".join([item.content for item in context_items])
        final_context += f"--- TEXT CONTEXT ---\n{text_context}\n"
    else:
        logger.info("Skipping text retrieval (doc_scope=none).")

    if fetch_images:
        logger.info(f"Retrieving images")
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
    logger.info("Node: generate_answer", extra={"color": "yellow"})
    task_type = state["task_type"]
    query = state["standalone_query"]
    context = state["context"]
    image_base64 = state.get("image_base64", None)
    
    if task_type not in tool_map:
        logger.warning(f"Unknown task type: {task_type}. Defaulting to chat.")
        return {"raw_answer": "I'm sorry, I'm not sure how to handle that request."}
        
    tool_function = tool_map[task_type]
    
    try:
        raw_answer = tool_function.invoke({"query": query, "context": context, "image_base64": image_base64})
        return {"raw_answer": raw_answer}
    except Exception as e:
        logger.error(f"Error executing generation tool {task_type}: {e}", exc_info=True)
        return {"raw_answer": "Error: Could not generate the response."}

# NODE 5: Simple Chat
def node_chat(state: AgentState) -> dict:
    logger.info("Node: chat", extra={"color": "yellow"})
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Respond to the user's chat message. Ignore any statements about sending emails or exporting to documents."),
        ("placeholder", "{chat_history}"),
        ("user", "{input}")
    ])
    chain = prompt | ROUTING_LLM | StrOutputParser()
    answer = chain.invoke({
        "chat_history": state["messages"][:-1],
        "input": state["messages"][-1].content
    })
    return {"messages": [AIMessage(content=answer)], "raw_answer": answer}

# NODE 6: Format Answer (Tool Call)
def node_format_answer(state: AgentState) -> dict:
    """Formats the raw answer from the generation node."""
    logger.info("Node: format_answer", extra={"color": "yellow"})
    
    try:
        formatted_answer = format_as_markdown.invoke({"raw_content": state["raw_answer"], "query": state["standalone_query"]})
        return {"messages": [AIMessage(content=formatted_answer)], "raw_answer": formatted_answer}
    except Exception as e:
        logger.error(f"Error in format_answer node: {e}", exc_info=True)
        return {"messages": [AIMessage(content=state["raw_answer"])], "raw_answer": state["raw_answer"]}

# NODE 7: Send Email
def node_send_email(state: AgentState) -> dict:
    """Sends email if needed."""
    logger.info("Node: send_email", extra={"color": "yellow"})
    
    recipient_email = state.get("recipient_email")
    
    # If no email provided, ask user to provide it
    if not recipient_email:
        return {
            "messages": [AIMessage(content="Please provide the recipient's email address to send the content.")]
        }
    
    # Validate email format (basic)
    if "@" not in recipient_email or "." not in recipient_email:
        return {
            "messages": [AIMessage(content=f"Invalid email address: {recipient_email}")]
        }
    
    tool_function = tool_map.get("send_email_tool")
    if not tool_function:
        return {
            "messages": [AIMessage(content="Email functionality is not available.")]
        }
    
    try:
        result = tool_function.invoke({
            "query": state["standalone_query"],
            "content": state["raw_answer"],
            "recipient_email": recipient_email
        })
        
        # Append email confirmation to the formatted answer
        current_answer = state["messages"][-1].content if state["messages"] else ""
        updated_answer = f"{current_answer}\n\n---\n\n{result}"
        
        return {
            "messages": [AIMessage(content=updated_answer)]
        }
        
    except Exception as e:
        logger.error(f"Error sending email: {e}", exc_info=True)
        return {
            "messages": [AIMessage(content=f"Error sending email: {str(e)}")]
        }

# NODE 8: Export Document
def node_export_document(state: AgentState) -> dict:
    """Exports content to requested format."""
    logger.info("Node: export_document", extra={"color": "yellow"})
    
    export_format = state.get("export_format")
    
    if not export_format:
        return {
            "messages": [AIMessage(content="No export format specified.")]
        }
    
    # Map format to tool
    export_tool_map = {
        "docx": export_to_docx,
        "pptx": export_to_pptx,
        "pdf": export_to_pdf
    }
    
    tool_function = export_tool_map.get(export_format.lower())
    
    if not tool_function:
        return {
            "messages": [AIMessage(content=f"Unsupported export format: {export_format}")]
        }
    
    try:
        # Get the formatted answer from messages
        formatted_content = state["messages"][-1].content if state["messages"] else state.get("raw_answer", "")
        
        # Extract title from query
        title = state["standalone_query"][:50] + "..." if len(state["standalone_query"]) > 50 else state["standalone_query"]
        
        result = tool_function.invoke({
            "content": formatted_content,
            "title": title
        })
        
        # Append export confirmation to the answer
        current_answer = state["messages"][-1].content if state["messages"] else ""
        updated_answer = f"{current_answer}\n\n---\n\n{result}"
        
        return {
            "messages": [AIMessage(content=updated_answer)]
        }
        
    except Exception as e:
        logger.error(f"Error exporting document: {e}", exc_info=True)
        return {
            "messages": [AIMessage(content=f"Error exporting document: {str(e)}")]
        }
    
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

def route_after_format(state: AgentState) -> str:
    """Decides next step after formatting."""
    if state.get("needs_export", False):
        return "export_document"
    elif state.get("needs_email", False):
        return "send_email"
    return END

def route_after_export(state: AgentState) -> str:
    """Decides if email should be sent after export."""
    if state.get("needs_email", False):
        return "send_email"
    return END

def get_langgraph_agent():
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("generate_standalone_query", node_generate_standalone_query)
    workflow.add_node("agent_router", node_agent_router)
    workflow.add_node("retrieve_context", node_retrieve_context)
    workflow.add_node("generate_answer", node_generate_answer)
    workflow.add_node("chat", node_chat)
    workflow.add_node("format_answer", node_format_answer)
    workflow.add_node("send_email", node_send_email)  
    workflow.add_node("export_document", node_export_document)

    # Set Entry Point
    workflow.set_entry_point("generate_standalone_query")
    
    # Add Edges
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
    workflow.add_edge("generate_answer", "format_answer")

    workflow.add_conditional_edges(
        "chat",
        route_after_format,
        {
            "export_document": "export_document",
            "send_email": "send_email",
            END: END
        }
    )

    workflow.add_conditional_edges(
        "format_answer",
        route_after_format,
        {
            "export_document": "export_document",
            "send_email": "send_email",
            END: END
        }
    )
    
    workflow.add_conditional_edges(
        "export_document",
        route_after_export,
        {
            "send_email": "send_email",
            END: END
        }
    )
    
    # workflow.add_edge("chat", END)
    # workflow.add_edge("format_answer", END)
    workflow.add_edge("send_email", END)
    
    checkpointer = MemorySaver()
    logger.info("Agent compiled successfully with stateful context and checkpointer.")
    
    return workflow.compile(checkpointer=checkpointer)