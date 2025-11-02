import os
import sys
import json
from typing import TypedDict, List, Dict, Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.llm_core.models import ROUTING_LLM, AVAILABLE_MODELS
from src.agent.tools import retrieve_text_context
import logging
try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)


# Define Agent State
class AgentState(TypedDict):
    input: str
    chat_history: List[Dict] # Streamlit format: {"role": "user", "content": "..."}
    model_name: str         # The model user selected (e.g., "gemini-1.5-pro")
    image_base64: str | None # The optional image
    
    # Fields to be filled by the graph
    standalone_query: str   # The rephrased query
    context: str            # The retrieved RAG context
    answer: str             # The final answer
    
def _format_history_for_chains(chat_history: List[Dict]) -> List[HumanMessage | AIMessage]:
    """Converts Streamlit-style history to LangChain-style messages."""
    messages = []
    for msg in chat_history:
        if msg.get('role') == 'user':
            messages.append(HumanMessage(content=msg.get('content')))
        elif msg.get('role') == 'assistant':
            messages.append(AIMessage(content=msg.get('content')))
    return messages

def node_generate_standalone_query(state: AgentState) -> dict:
    """
    Rephrases the user's input into a standalone query based on chat history.
    """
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
    
    chain = (
        rephrase_prompt
        | ROUTING_LLM # Use the fast Gemini-Flash model
        | StrOutputParser()
    )
    
    standalone_query = chain.invoke({
        "input": query,
        "chat_history": _format_history_for_chains(history)
    })
    
    logger.info(f"Standalone query: {standalone_query}")
    return {"standalone_query": standalone_query}

def node_route_for_retrieval(state: AgentState) -> Literal["retrieve", "chat"]:
    """
    Decides whether the query needs RAG (retrieval) or is just conversational.
    """
    logger.info("--- Node: route_for_retrieval ---")
    
    # If an image is provided, we *always* retrieve context
    if state.get("image_base64"):
        logger.info("Image detected, routing to retrieve.")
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
    """
    Calls the RAG retriever tool to get text context.
    """
    logger.info("--- Node: retrieve_context ---")
    query = state["standalone_query"]
    
    # Call our LangChain tool
    context = retrieve_text_context.invoke({"query": query})
    
    return {"context": context}

def node_generate_answer(state: AgentState) -> dict:
    """
    Generates the final answer using the *selected* model, history, and context.
    """
    logger.info("--- Node: generate_answer ---")
    query = state["input"]
    history = state["chat_history"]
    context = state.get("context", "No context provided.")
    model_name = state["model_name"]
    image_base64 = state.get("image_base64")
    
    # Select the model the user chose
    llm = AVAILABLE_MODELS.get(model_name)
    if not llm:
        logger.warning(f"Model '{model_name}' not found. Defaulting to Gemini-Flash.")
        llm = ROUTING_LLM
        
    logger.info(f"Generating answer with model: {model_name}")

    # Prepare inputs
    chat_history_messages = _format_history_for_chains(history)
    
    # --- Handle Multimodal (MedGemma) ---
    if model_name == "google/medgemma-4b-it":
        # if not image_base64:
        #     return {"answer": "Error: You selected the MedGemma model but did not upload an image."}
        
        # Create the multimodal prompt for MedGemma
        prompt_text = f"""
        You are a medical expert. Analyze the provided image.
        Use the following text context to help in your analysis.
        Answer the user's query based on the image and the context.
        
        --- CONTEXT ---
        {context}
        --- END CONTEXT ---
        
        Query: {query}
        """
        # LangChain standard for multimodal input
        user_message = HumanMessage(content=[
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{image_base64}"}
        ])
        
        # Combine history (text-only) with new multimodal message
        full_prompt_messages = chat_history_messages + [user_message]

    # --- Handle Text-Only (Gemini) ---
    else:
        system_prompt = f"""
        You are an expert AI assistant. Answer the user's query based on the chat history and the provided context.
        If the query is conversational, chat normally.
        If the query requires knowledge, use the context. If the context does not contain the answer, state that.
        
        --- CONTEXT ---
        {context}
        --- END CONTEXT ---
        """
        full_prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("placeholder", "{chat_history}"),
            ("user", "{input}")
        ])
        # We invoke the chain directly
        chain = full_prompt | llm | StrOutputParser()
        answer = chain.invoke({
            "chat_history": chat_history_messages,
            "input": query
        })
        return {"answer": answer}

    # If it was MedGemma, invoke the model
    try:
        response = llm.invoke(full_prompt_messages)
        return {"answer": response.content}
    except Exception as e:
        logger.error(f"Error invoking MedGemma: {e}", exc_info=True)
        return {"answer": "Error processing image with MedGemma."}


def get_langgraph_agent():
    """
    Compiles and returns the main LangGraph agent.
    """
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("generate_standalone_query", node_generate_standalone_query)
    workflow.add_node("retrieve_context", node_retrieve_context)
    workflow.add_node("generate_answer", node_generate_answer)
    workflow.add_node("generate_chat_answer", node_generate_answer) # A separate node for clarity

    # Define edges
    workflow.set_entry_point("generate_standalone_query")
    
    # After generating standalone query, decide to retrieve or chat
    workflow.add_conditional_edges(
        "generate_standalone_query",
        node_route_for_retrieval,
        {
            "retrieve": "retrieve_context", # If RAG, go to retrieve
            "chat": "generate_chat_answer"  # If chat, go straight to answer
        }
    )
    
    # After retrieving context, generate an answer
    workflow.add_edge("retrieve_context", "generate_answer")
    
    # After generating an answer, end
    workflow.add_edge("generate_answer", END)
    workflow.add_edge("generate_chat_answer", END)
    
    # Compile the graph
    return workflow.compile()

if __name__ == "__main__":    
    # 1. Set Gemini Key
    from dotenv import load_dotenv
    load_dotenv()
    
    # 2. Compile the agent
    app = get_langgraph_agent()
    
    # 3. Run a text-only query
    print("--- Test 1: Text-only RAG ---")
    inputs = {
        "input": "What is malaria?", 
        "chat_history": [], 
        "model_name": "gemini-1.5-flash", 
        "image_base64": None
    }
    for event in app.stream(inputs):
        print(event)
    
    # 4. Run a follow-up query
    print("\n--- Test 2: Follow-up RAG ---")
    inputs = {
        "input": "What are its symptoms?", 
        "chat_history": [
            {"role": "user", "content": "What is malaria?"},
            {"role": "assistant", "content": "Malaria is a mosquito-borne infectious disease..."}
        ], 
        "model_name": "gemini-1.5-flash", 
        "image_base64": None
    }
    for event in app.stream(inputs):
        print(event)

    # 5. Run a chat query
    print("\n--- Test 3: Conversational ---")
    inputs = {
        "input": "Thank you!", 
        "chat_history": [
            {"role": "user", "content": "What are its symptoms?"},
            {"role": "assistant", "content": "Symptoms include fever, chills, and headache."}
        ], 
        "model_name": "gemini-1.5-flash", 
        "image_base64": None
    }
    for event in app.stream(inputs):
        print(event)