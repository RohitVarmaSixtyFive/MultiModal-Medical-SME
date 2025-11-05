import os
import sys
import httpx
from typing import Any, List, Iterator, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage, SystemMessage, HumanMessage
from langchain_core.outputs import ChatResult, ChatGeneration
import dotenv

dotenv.load_dotenv()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
BIOMISTRAL_URL = "http://localhost:8000/generate"
MEDGEMMA_IMG_URL = "http://localhost:8001/generate_with_image"
MEDGEMMA_TEXT_URL = "http://localhost:8001/generate_text_only"

if not GEMINI_API_KEY:
    print("CRITICAL: GEMINI_API_KEY environment variable not set.")
    sys.exit(1)

def _format_history_for_local_servers(messages: List[BaseMessage]) -> str:
    """Converts LangChain messages to a simple string for our local servers."""
    history_str = ""
    for msg in messages:
        if isinstance(msg, HumanMessage):
            # Handle both string and list content (for multimodal)
            if isinstance(msg.content, list):
                text_part = next((part["text"] for part in msg.content if part["type"] == "text"), "")
                history_str += f"User: {text_part}\n"
            else:
                history_str += f"User: {msg.content}\n"
        elif isinstance(msg, AIMessage):
            history_str += f"Assistant: {msg.content}\n"
    return history_str.strip()

# Gemini 2.5 Pro (High Quality)
llm_gemini_pro = ChatGoogleGenerativeAI(
    model="gemini-2.5-pro",
    google_api_key=GEMINI_API_KEY,
    temperature=0.1
)

# Gemini 2.5 Flash (Fast)
llm_gemini_flash = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GEMINI_API_KEY,
    temperature=0.1
)

class ChatLocalTransformerServer(BaseChatModel):
    """
    Custom LangChain wrapper for our simple /generate FastAPI servers.
    """
    api_url: str
    http_client: httpx.Client = httpx.Client(timeout=300.0)

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        
        # Get the history and the last prompt
        history_str = _format_history_for_local_servers(messages[:-1])
        last_prompt = messages[-1].content
        
        payload = {"prompt": last_prompt, "history_str": history_str}
        
        try:
            response = self.http_client.post(self.api_url, json=payload)
            response.raise_for_status()
            response_text = response.json()['response_text']
        except Exception as e:
            response_text = f"Error calling model at {self.api_url}: {e}"
            
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=response_text))])

    @property
    def _llm_type(self) -> str:
        return "chat_local_transformer_server"

class ChatMedGemma(BaseChatModel):
    http_client: httpx.Client = httpx.Client(timeout=300.0)
    
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        
        image_base64: Optional[str] = None
        last_query = ""
        history_str = _format_history_for_local_servers(messages) # Get full history

        # Find the last human message for prompt and image
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                content = msg.content
                if isinstance(content, list):
                    for part in content:
                        if part.get("type") == "text":
                            last_query = part["text"]
                        elif part.get("type") == "image_url":
                            image_base64 = part["image_url"].split(",")[1]
                else:
                    last_query = content
                break
        
        try:
            if image_base64:
                payload = {"prompt": last_query, "image_base64": image_base64}
                response = self.http_client.post(MEDGEMMA_IMG_URL, json=payload)
            else:
                payload = {"prompt": last_query, "history_str": history_str}
                response = self.http_client.post(MEDGEMMA_TEXT_URL, json=payload)
                
            response.raise_for_status()
            response_text = response.json()['response_text']
            
        except Exception as e:
            response_text = f"Error: Failed to call MedGemma server: {e}"
            
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=response_text))])

    @property
    def _llm_type(self) -> str:
        return "chat_medgemma_local"

# --- Instantiate All Models ---
llm_biomistral = ChatLocalTransformerServer(api_url=BIOMISTRAL_URL)
llm_medgemma = ChatMedGemma()

# Model Dictionary
AVAILABLE_MODELS = {
    "gemini-1.5-pro": llm_gemini_pro,
    "gemini-1.5-flash": llm_gemini_flash,
    "google/medgemma-4b-it": llm_medgemma,
    "biomistral-7b": llm_biomistral,
}

ROUTING_LLM = llm_gemini_flash