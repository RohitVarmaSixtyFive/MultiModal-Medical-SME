import streamlit as st
import httpx
import os
from PIL import Image
import io
import json

# --- Configuration ---
FASTAPI_SERVER_URL = "http://localhost:8080/chat"
st.set_page_config(page_title="Pathology SME Agent", layout="wide")
st.title("Pathology SME Agent 💬")

# Define available models
# This must match the keys in src/llm_core/models.py
AVAILABLE_MODELS = {
    "Gemini 2.5 Pro (High Quality)": "gemini-2.5-pro",
    "Gemini 2.5 Flash (Fast)": "gemini-2.5-flash",
    "MedGemma (Local Image Model)": "google/medgemma-4b-it",
}
# Define which models are multimodal
MULTIMODAL_MODELS = {"google/medgemma-4b-it"}

# --- Sidebar ---
st.sidebar.header("Configuration")
selected_model_name_display = st.sidebar.selectbox(
    "Choose your expert model:",
    options=list(AVAILABLE_MODELS.keys())
)
# Get the actual model ID
selected_model_id = AVAILABLE_MODELS[selected_model_name_display]

# --- Conditional File Uploader ---
st.sidebar.header("Upload an Image")
if selected_model_id in MULTIMODAL_MODELS:
    uploaded_file = st.sidebar.file_uploader(
        "Upload an image for analysis", 
        type=["png", "jpg", "jpeg"]
    )
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.sidebar.image(image, caption="Uploaded Image", use_column_width=True)
else:
    uploaded_file = None
    st.sidebar.info("Select the MedGemma model to enable image uploads.")

# --- Chat History ---
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hello! Please select a model and ask me a question."}]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Chat Input ---
if prompt := st.chat_input("What is your question?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Prepare data for FastAPI
    files = None
    image_bytes = None
    
    # Get all history *except* the message we just added
    chat_history = st.session_state.messages[:-1]
    
    if uploaded_file and selected_model_id in MULTIMODAL_MODELS:
        image_bytes = uploaded_file.getvalue()
        files = {"image": (uploaded_file.name, image_bytes, uploaded_file.type)}
    
    # Send all data as form fields
    data = {
        "query": prompt,
        "history_json": json.dumps(chat_history),
        "model_name": selected_model_id # <-- Send the selected model
    }
    
    with st.spinner("Thinking..."):
        try:
            with httpx.Client(timeout=600.0) as client:
                # We must send data and files separately
                response = client.post(FASTAPI_SERVER_URL, data=data, files=files)
            
            response.raise_for_status()
            
            result = response.json()
            response_text = result.get("response", "No response text found.")
            
            with st.chat_message("assistant"):
                st.markdown(response_text)
            
            st.session_state.messages.append({"role": "assistant", "content": response_text})

        except httpx.HTTPStatusError as e:
            error_msg = f"HTTP error occurred: {e.response.status_code} - {e.response.text}"
            st.error(error_msg)
        except httpx.RequestError as e:
            error_msg = f"An error occurred while connecting to the server. Is it running? Error: {e}"
            st.error(error_msg)
        except Exception as e:
            error_msg = f"An unexpected error occurred: {str(e)}"
            st.error(error_msg)