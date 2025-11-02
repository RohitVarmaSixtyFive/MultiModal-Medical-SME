import os
import sys
import logging
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
# --- IMPORT CHANGES ---
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image
import io
import base64

# --- Setup Logger ---
# Add 'src' to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)

# --- Configuration ---
MODEL_ID = "google/medgemma-4b-it"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Use torch.float16 if bfloat16 is not available (e.g., older GPUs)
DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


# --- LOAD MODEL (UPDATED) ---
logger.info(f"Loading MedGemma model: {MODEL_ID} on {DEVICE}...")
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    torch_dtype=DTYPE,
    device_map=DEVICE,
    trust_remote_code=True,
)
# Load processor instead of tokenizer
processor = AutoProcessor.from_pretrained(MODEL_ID, use_fast=True)

logger.info("MedGemma model and processor loaded successfully.")

# --- API Setup ---
app = FastAPI()

class ImageQueryRequest(BaseModel):
    prompt: str
    image_base64: str # Base64-encoded image string

class QueryResponse(BaseModel):
    response_text: str

@app.post("/generate_with_image", response_model=QueryResponse)
async def generate_with_image(request: ImageQueryRequest):
    """
    Handles a query with both text and an image using the correct processor.
    """
    logger.info("MedGemma server received image query.")
    try:
        # 1. Decode Image
        image_bytes = base64.b64decode(request.image_base64)
        image = Image.open(io.BytesIO(image_bytes))

        # 2. Format Messages (NEW SYNTAX)
        # We can add the system prompt here as per your example.
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "You are an expert radiologist and medical assistant."}]
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": request.prompt},
                    {"type": "image", "image": image}
                ]
            }
        ]
        
        # 3. Process inputs (NEW SYNTAX)
        # The processor handles tokenization and image preparation
        inputs = processor.apply_chat_template(
            messages, 
            add_generation_prompt=True, 
            tokenize=True,
            return_dict=True, 
            return_tensors="pt"
        ).to(model.device, dtype=DTYPE)

        # 4. Get input length (NEW)
        # This is crucial for separating the prompt from the generated response
        input_len = inputs["input_ids"].shape[-1]

        # 5. Generate
        with torch.inference_mode():
            generation = model.generate(
                **inputs,
                max_new_tokens=1024, # Increased token limit
                do_sample=False
            )
            
            # 6. Slice to get only new tokens (NEW)
            generation = generation[0][input_len:]

        # 7. Decode (NEW)
        decoded_text = processor.decode(generation, skip_special_tokens=True)

        logger.info("MedGemma generation successful.")
        return QueryResponse(response_text=decoded_text.strip())

    except Exception as e:
        logger.error(f"Error in MedGemma server: {e}", exc_info=True)
        return QueryResponse(response_text="Error: Could not process the request.")

if __name__ == "__main__":
    logger.info("Starting MedGemma FastAPI server on port 8001...")
    # Run this in a separate terminal from the MedQwen server
    uvicorn.run(app, host="0.0.0.0", port=8001)