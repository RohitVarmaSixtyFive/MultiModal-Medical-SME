import os
import sys
import logging
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image
import io
import base64
from typing import Optional # <-- Import Optional

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)

MODEL_ID = "google/medgemma-4b-it"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


logger.info(f"Loading MedGemma model: {MODEL_ID} on {DEVICE}...")
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    torch_dtype=DTYPE,
    device_map=DEVICE,
    trust_remote_code=True,
)
processor = AutoProcessor.from_pretrained(MODEL_ID, use_fast=True)

logger.info("MedGemma model and processor loaded successfully.")

# API Setup
app = FastAPI()

class ImageQueryRequest(BaseModel):
    prompt: str
    image_base64: str # Base64-encoded image string
    system_prompt: Optional[str] = None 

class TextQueryRequest(BaseModel):
    prompt: str
    history_str: str # Pass history for context
    system_prompt: Optional[str] = None 

class QueryResponse(BaseModel):
    response_text: str

@app.post("/generate_with_image", response_model=QueryResponse)
async def generate_with_image(request: ImageQueryRequest):
    """
    Handles a query with both text and an image.
    """
    logger.info("MedGemma server received image query.")
    try:
        image_bytes = base64.b64decode(request.image_base64)
        image = Image.open(io.BytesIO(image_bytes))

        system_content = request.system_prompt or "You are an expert radiologist and medical assistant."
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_content}]},
            {"role": "user", "content": [
                {"type": "text", "text": request.prompt},
                {"type": "image", "image": image}
            ]}
        ]

        logger.info(f"System Prompt : {system_content}", extra={"color": "cyan"})
        logger.info(f"User Prompt : {request.prompt}", extra={"color": "green"})
        
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt"
        ).to(model.device, dtype=DTYPE)

        input_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            generation = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
            generation = generation[0][input_len:]

        decoded_text = processor.decode(generation, skip_special_tokens=True)

        logger.info(f"Model Output : {decoded_text.strip()}", extra={"color": "yellow"})

        logger.info("MedGemma text generation with image successful.")
        return QueryResponse(response_text=decoded_text.strip())

    except Exception as e:
        logger.error(f"Error in MedGemma server (image): {e}", exc_info=True)
        return QueryResponse(response_text="Error: Could not process the image request.")

@app.post("/generate_text_only", response_model=QueryResponse)
async def generate_text_only(request: TextQueryRequest):
    """
    Handles a text-only query using MedGemma.
    """
    logger.info("MedGemma server received text-only query.")
    try:
        prompt = f"""
        Chat History:
        {request.history_str}
        
        User Query: {request.prompt}
        """


        system_content = request.system_prompt or "You are an expert pathologist and medical assistant."
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_content}]},
            {"role": "user", "content": [{"type": "text", "text": prompt}]}
        ]

        logger.info(f"System Prompt : {system_content}", extra={"color": "cyan"})
        logger.info(f"User Prompt : {prompt}", extra={"color": "green"})
    
        
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt"
        ).to(model.device, dtype=DTYPE)

        input_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            generation = model.generate(**inputs, max_new_tokens=8192, do_sample=False)
            generation = generation[0][input_len:]

        decoded_text = processor.decode(generation, skip_special_tokens=True)


        logger.info(f"Model Output : {decoded_text.strip()}", extra={"color": "yellow"})
        
        logger.info("MedGemma text-only generation successful.")
        return QueryResponse(response_text=decoded_text.strip())

    except Exception as e:
        logger.error(f"Error in MedGemma server (text-only): {e}", exc_info=True)
        return QueryResponse(response_text="Error: Could not process the text-only request.")

if __name__ == "__main__":
    logger.info("Starting MedGemma FastAPI server on port 8001...")
    uvicorn.run(app, host="0.0.0.0", port=8001)