import os
import sys
import httpx
from typing import Any, List, Iterator
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage, SystemMessage, HumanMessage
from langchain_core.outputs import ChatResult, ChatGeneration
import dotenv

dotenv.load_dotenv()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
MEDGEMMA_URL = "http://localhost:8001/generate_with_image"

if not GEMINI_API_KEY:
    print("CRITICAL: GEMINI_API_KEY environment variable not set.")
    sys.exit(1)


# 1. Gemini 2.5 Pro (High Quality)
llm_gemini_pro = ChatGoogleGenerativeAI(
    model="gemini-2.5-pro",
    google_api_key=GEMINI_API_KEY,
    temperature=0.1
)

# 2. Gemini 2.5 Flash (Fast)
llm_gemini_flash = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GEMINI_API_KEY,
    temperature=0.1
)

# 3. MedGemma (Local Multimodal)

class ChatMedGemma(BaseChatModel):
    """
    Custom LangChain wrapper for the MedGemma FastAPI server.
    """
    http_client: httpx.Client = httpx.Client(timeout=300.0)
    
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: List[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        
        # Find the user's prompt and image
        user_prompt = ""
        image_base64 = None
        
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                user_prompt = msg.content
                # In LangChain, multimodal content is a list
                if isinstance(msg.content, list):
                    for part in msg.content:
                        if part.get("type") == "text":
                            user_prompt = part["text"]
                        elif part.get("type") == "image_url":
                            image_base64 = part["image_url"].split(",")[1]
                break
        
        # if not image_base64:
        #     raise ValueError("MedGemma was called, but no image was provided in the input.")

        # Call the FastAPI server
        payload = {
            "prompt": user_prompt,
            "image_base64": image_base64
        }
        
        try:
            response = self.http_client.post(MEDGEMMA_URL, json=payload)
            response.raise_for_status()
            response_text = response.json()['response_text']
        except httpx.RequestError as e:
            raise RuntimeError(f"Failed to call MedGemma server: {e}")
            
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=response_text))])

    @property
    def _llm_type(self) -> str:
        return "chat_medgemma_local"

llm_medgemma_local = ChatMedGemma()

# Model Dictionary
AVAILABLE_MODELS = {
    "gemini-1.5-pro": llm_gemini_pro,
    "gemini-1.5-flash": llm_gemini_flash,
    "google/medgemma-4b-it": llm_medgemma_local,
}

ROUTING_LLM = llm_gemini_flash