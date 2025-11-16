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

MEDGEMMA_IMG_URL = "http://localhost:8001/generate_with_image"
MEDGEMMA_TEXT_URL = "http://localhost:8001/generate_text_only"

GEMINI_QUERY_GEN_KEY = os.environ.get("GEMINI_QUERY_GEN_KEY")  # For query generation
GEMINI_ROUTING_KEY = os.environ.get("GEMINI_ROUTING_KEY")  # For routing decisions
GEMINI_CHAT_KEY = os.environ.get("GEMINI_CHAT_KEY")  # For general chat
GEMINI_REASONING_KEY = os.environ.get("GEMINI_REASONING_KEY")  # For reasoning steps
GEMINI_MEDIC_EXPERT_TEXT_KEY = os.environ.get("GEMINI_MEDIC_EXPERT_TEXT_KEY")  # For medical expert text-only queries
GEMINI_FORMATTER_KEY = os.environ.get("GEMINI_FORMATTER_KEY")  # For formatting responses
GEMINI_PRESENTATION_KEY = os.environ.get("GEMINI_PRESENTATION_KEY")  # For presentation generation
GEMINI_MODERATOR_KEY = os.environ.get("GEMINI_MODERATOR_KEY")  # For input moderation

# MedGemma LLM Wrapper
class ChatMedGemma(BaseChatModel):
    """
    Custom LangChain wrapper for the MedGemma FastAPI server.
    It routes to the text or image endpoint
    and passes the system prompt.
    """
    http_client: httpx.Client = httpx.Client(timeout=300.0)
    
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

llm_gemini_query_gen = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    google_api_key=GEMINI_QUERY_GEN_KEY,
    temperature=0.1
)

llm_gemini_routing = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    google_api_key=GEMINI_ROUTING_KEY,
    temperature=0.1
)

llm_chat = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    google_api_key=GEMINI_CHAT_KEY,
    temperature=0.1
)

llm_reasoning = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite", # TODO: MAKE PRO
    google_api_key=GEMINI_REASONING_KEY,
    temperature=0.1
)

llm_medic_expert_text = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite", # TODO: MAKE PRO
    google_api_key=GEMINI_MEDIC_EXPERT_TEXT_KEY,
    temperature=0.1
)

llm_medic_expert_images = ChatMedGemma()

llm_formatter = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    google_api_key=GEMINI_FORMATTER_KEY,
    temperature=0.1
)

llm_presentation = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    google_api_key=GEMINI_PRESENTATION_KEY,
    temperature=0.1
)

llm_moderator = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    google_api_key=GEMINI_MODERATOR_KEY,
    temperature=0.1
)

QUERY_GEN_LLM = llm_gemini_query_gen
ROUTING_LLM = llm_gemini_routing 
CHAT_LLM = llm_chat
REASONING_LLM = llm_reasoning
MEDIC_EXPERT_TEXT_LLM = llm_medic_expert_text
MEDIC_EXPERT_IMAGE_LLM = llm_medic_expert_images
FORMATTER_LLM = llm_formatter
PRESENTATION_LLM = llm_presentation
MODERATOR_LLM = llm_moderator
