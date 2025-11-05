import os
import sys
import json
from typing import TypedDict, List, Dict
from typing_extensions import Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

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
    from src.llm_core.models import ROUTING_LLM, AVAILABLE_MODELS
    from src.agent.tools import retrieve_text_context
except ImportError as e:
    logger.critical(f"Failed to import agent modules: {e}", exc_info=True)
    sys.exit(1)

# --- 1. Define Agent State ---
class AgentState(TypedDict):
    input: str
    chat_history: List[Dict]
    model_name: str
    image_base64: str | None
    
    standalone_query: str
    context: str
    answer: str
    
# --- 2. Helper Functions ---
def _format_history_for_chains(chat_history: List[Dict]) -> List[HumanMessage | AIMessage]:
    messages = []
    for msg in chat_history:
        if msg.get('role') == 'user':
            messages.append(HumanMessage(content=msg.get('content')))
        elif msg.get('role') == 'assistant':
            messages.append(AIMessage(content=msg.get('content')))
    return messages

# --- 3. Define Graph Nodes ---
def node_generate_standalone_query(state: AgentState) -> dict:
    logger.info("--- Node: generate_standalone_query ---")
    query = state["input"]
    history = state["chat_history"]
    
    if not history:
        logger.info("No history, query is standalone.")
        return {"standalone_query": query}

    rephrase_prompt = ChatPromptTemplate.from_messages([
        ("placeholder", "{chat_history}"),
        ("user", "{input}"),
        ("user", "Given the above conversation, generate a search query to look up in order to get information relevant to the conversation. Just return the query, nothing else.")
    ])
    
    chain = rephrase_prompt | ROUTING_LLM | StrOutputParser()
    standalone_query = chain.invoke({
        "input": query,
        "chat_history": _format_history_for_chains(history)
    })
    
    logger.info(f"Standalone query: {standalone_query}")
    return {"standalone_query": standalone_query}


def node_route_for_retrieval(state: AgentState) -> Literal["retrieve", "chat"]:
    logger.info("--- Node: route_for_retrieval ---")
    
    # If the user selected MedGemma, we *always* retrieve context
    if state["model_name"] == "google/medgemma-4b-it":
        logger.info("MedGemma selected, routing to retrieve context.")
        return "retrieve"

    router_prompt = ChatPromptTemplate.from_template(
        """
        You are an expert dispatcher. Given a user query, classify it:
        1. 'conversational': For general chat, hellos, thank-yous.
        2. 'rag_query': For any expert question that requires knowledge retrieval.
        
        User Query: {standalone_query}
        
        Classification (return *only* 'conversational' or 'rag_query'):
        """
    )
    
    chain = router_prompt | ROUTING_LLM | StrOutputParser()
    route = chain.invoke({"standalone_query": state["standalone_query"]})
    
    logger.info(f"Route classified as: {route}")
    if "rag_query" in route.lower():
        return "retrieve"
    else:
        return "chat"


def node_retrieve_context(state: AgentState) -> dict:
    logger.info("--- Node: retrieve_context ---")
    query = state["standalone_query"]
    context = retrieve_text_context.invoke({"query": query})
    return {"context": context}


def node_generate_answer(state: AgentState) -> dict:
    logger.info("--- Node: generate_answer ---")
    query = state["input"]
    history = state["chat_history"]
    context = state.get("context", "No context was retrieved.") # Use default if 'chat' route
    model_name = state["model_name"]
    image_base64 = state.get("image_base64")
    
    llm = AVAILABLE_MODELS.get(model_name)
    if not llm:
        logger.warning(f"Model '{model_name}' not found. Defaulting to Gemini-Flash.")
        llm = ROUTING_LLM
        
    logger.info(f"Generating answer with model: {model_name}")

    chat_history_messages = _format_history_for_chains(history)
    
    system_prompt = f"""
    You are an expert AI assistant. Answer the user's query based on the chat history and the provided context.
    If the query is conversational, chat normally.
    If the query requires knowledge, use the context. If the context does not contain the answer, state that.
    
    --- CONTEXT ---
    {context}
    --- END CONTEXT ---
    """
    
    # Create the final prompt
    full_prompt_messages = [SystemMessage(content=system_prompt)] + chat_history_messages
    
    # Handle multimodal input
    if model_name == "google/medgemma-4b-it" and image_base64:
        logger.info("Building multimodal prompt for MedGemma")
        user_message = HumanMessage(content=[
            {"type": "text", "text": query},
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{image_base64}"}
        ])
    else:
        user_message = HumanMessage(content=query)
        
    full_prompt_messages.append(user_message)

    try:
        response = llm.invoke(full_prompt_messages)
        return {"answer": response.content}
    except Exception as e:
        logger.error(f"Error invoking model {model_name}: {e}", exc_info=True)
        return {"answer": f"Error generating answer with {model_name}."}

# --- 4. Build the Graph ---

def get_langgraph_agent():
    workflow = StateGraph(AgentState)

    workflow.add_node("generate_standalone_query", node_generate_standalone_query)
    workflow.add_node("retrieve_context", node_retrieve_context)
    workflow.add_node("generate_answer", node_generate_answer)

    workflow.set_entry_point("generate_standalone_query")
    
    workflow.add_conditional_edges(
        "generate_standalone_query",
        node_route_for_retrieval,
        {
            "retrieve": "retrieve_context",
            "chat": "generate_answer" # Go straight to answer, context will be empty
        }
    )
    
    workflow.add_edge("retrieve_context", "generate_answer")
    workflow.add_edge("generate_answer", END)
    
    return workflow.compile()