import os
import sys
import httpx
from typing import Any, List, Iterator, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage, SystemMessage, HumanMessage
from langchain_core.outputs import ChatResult, ChatGeneration
from langchain.memory import ConversationSummaryBufferMemory
from langchain_core.messages import SystemMessage, messages_from_dict, messages_to_dict
import dotenv

import logging
try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)

dotenv.load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
MEDGEMMA_IMG_URL = "http://localhost:8001/generate_with_image"
MEDGEMMA_TEXT_URL = "http://localhost:8001/generate_text_only"

if not GEMINI_API_KEY:
    logger.critical("GEMINI_API_KEY environment variable not set.")
    sys.exit(1)

def _format_history_for_local_servers(messages: List[BaseMessage]) -> str:
    """Converts LangChain messages to a simple string for our local servers."""
    history_str = ""
    for msg in messages:
        if isinstance(msg, HumanMessage):
            if isinstance(msg.content, list):
                text_part = next((part["text"] for part in msg.content if part["type"] == "text"), "")
                history_str += f"User: {text_part}\n"
            else:
                history_str += f"User: {msg.content}\n"
        elif isinstance(msg, AIMessage):
            history_str += f"Assistant: {msg.content}\n"
    return history_str.strip()

def _get_summarized_history_string(messages: List[BaseMessage], summarizer_llm: BaseChatModel) -> str:
    """
    Loads messages into a summary buffer and returns a
    string of the summarized history.
    """
    if not messages:
        return ""
    
    memory = ConversationSummaryBufferMemory(
        llm=summarizer_llm,
        max_token_limit=2048,
        return_messages=True
    )
    
    for msg in messages:
        if isinstance(msg, HumanMessage):
            memory.chat_memory.add_user_message(msg.content)
        elif isinstance(msg, AIMessage):
            memory.chat_memory.add_ai_message(msg.content)
    
    summarized_messages = memory.load_memory_variables({})["history"]
    
    history_str = ""
    for msg in summarized_messages:
        if isinstance(msg, SystemMessage):
            history_str += f"Summary: {msg.content}\n"
        elif isinstance(msg, HumanMessage):
            if isinstance(msg.content, list):
                text_part = next((part["text"] for part in msg.content if part["type"] == "text"), "")
                history_str += f"User: {text_part}\n"
            else:
                history_str += f"User: {msg.content}\n"
        elif isinstance(msg, AIMessage):
            history_str += f"Assistant: {msg.content}\n"
    
    return history_str.strip()

# API LLMs (Gemini)
llm_gemini_pro = ChatGoogleGenerativeAI(
    model="gemini-2.5-pro",
    google_api_key=GEMINI_API_KEY,
    temperature=0.1
)

llm_gemini_flash = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GEMINI_API_KEY,
    temperature=0.1
)

# MedGemma LLM Wrapper
class ChatMedGemma(BaseChatModel):
    """
    Custom LangChain wrapper for the MedGemma FastAPI server.
    It routes to the text or image endpoint
    and passes the system prompt.
    """
    http_client: httpx.Client = httpx.Client(timeout=300.0)
    summarizer_llm: BaseChatModel
    
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        
        system_prompt = next((msg.content for msg in messages if isinstance(msg, SystemMessage)), None)
        user_and_ai_messages = [msg for msg in messages if not isinstance(msg, SystemMessage)]
        
        image_base64: Optional[str] = None
        last_query = ""
        history_str = ""

        if user_and_ai_messages:
            last_msg = user_and_ai_messages[-1]
            
            if isinstance(last_msg, HumanMessage):
                content = last_msg.content
                if isinstance(content, list):
                    for part in content:
                        if part.get("type") == "text":
                            last_query = part["text"]
                        elif part.get("type") == "image_url":
                            image_base64 = part["image_url"].split(",")[1]
                else:
                    last_query = last_msg.content
        
            history_messages = user_and_ai_messages[:-1]
            history_str = _get_summarized_history_string(history_messages, self.summarizer_llm)
        try:
            if image_base64:
                payload = {
                    "prompt": last_query, 
                    "image_base64": image_base64,
                    "system_prompt": system_prompt 
                }
                response = self.http_client.post(MEDGEMMA_IMG_URL, json=payload)
            else:
                payload = {
                    "prompt": last_query, 
                    "history_str": history_str,
                    "system_prompt": system_prompt
                }
                response = self.http_client.post(MEDGEMMA_TEXT_URL, json=payload)
                
            response.raise_for_status()
            response_text = response.json()['response_text']
            
        except Exception as e:
            response_text = f"Error: Failed to call MedGemma server: {e}"
            
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=response_text))])

    @property
    def _llm_type(self) -> str:
        return "chat_medgemma_local"

ROUTING_LLM = llm_gemini_flash
EXPERT_LLM = ChatMedGemma(summarizer_llm=llm_gemini_flash)
FORMATTER_LLM = llm_gemini_flash