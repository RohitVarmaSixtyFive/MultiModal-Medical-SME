import streamlit as st
import httpx
import os
import json
import uuid
import logging
import sys
from pathlib import Path

# --- Configuration ---
FASTAPI_SERVER_URL = "http://localhost:8080/chat"
CHAT_HISTORY_DIR = Path("chat_sessions")

# Ensure chat history directory exists
CHAT_HISTORY_DIR.mkdir(exist_ok=True)

# --- Logger Setup ---
import logging
try:
    from src.utils import logger
except ImportError:
    logging.basicConfig(level=logging.INFO, 
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                        stream=sys.stdout)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="Pathology SME Agent", layout="centered")

# --- Chat History Functions ---

def get_chat_list():
    """Scans the chat directory and returns a sorted list of chat sessions."""
    chat_files = sorted(
        CHAT_HISTORY_DIR.glob("*.json"), 
        key=os.path.getmtime, 
        reverse=True
    )
    chat_list = []
    for f in chat_files:
        try:
            data = json.loads(f.read_text())
            chat_list.append({
                "session_id": data.get("session_id"),
                "title": data.get("title", f.name)
            })
        except json.JSONDecodeError:
            logger.warning(f"Could not read chat file: {f.name}")
    return chat_list

def load_chat_session(session_id):
    """Loads a specific chat session into st.session_state."""
    filepath = CHAT_HISTORY_DIR / f"{session_id}.json"
    if filepath.exists():
        try:
            data = json.loads(filepath.read_text())
            st.session_state.messages = data.get("messages", [])
            st.session_state.session_id = data.get("session_id")
            st.session_state.current_chat_title = data.get("title", "Chat")
            logger.info(f"Loaded chat session: {session_id}")
        except Exception as e:
            logger.error(f"Failed to load chat {session_id}: {e}")
            st.error(f"Could not load chat: {e}")
            start_new_chat()
    else:
        logger.warning(f"Chat file not found: {session_id}, starting new chat.")
        start_new_chat()

def save_chat_session():
    """Saves the current chat session to a JSON file."""
    session_id = st.session_state.session_id
    messages = st.session_state.messages
    filepath = CHAT_HISTORY_DIR / f"{session_id}.json"
    
    title = st.session_state.get("current_chat_title", "New Chat")
    if title == "New Chat" and len(messages) > 1:
        for msg in messages:
            if msg["role"] == "user":
                title = msg["content"][:40] + "..."
                break
    
    st.session_state.current_chat_title = title
    
    try:
        data = {
            "session_id": session_id,
            "title": title,
            "messages": messages
        }
        filepath.write_text(json.dumps(data, indent=2))
        logger.info(f"Saved chat session: {session_id}")
    except Exception as e:
        logger.error(f"Failed to save chat {session_id}: {e}")

def start_new_chat():
    """Resets the session state to start a new chat."""
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = [{
        "role": "assistant", 
        "content": "Hello! I am your AI assistant for Pathology and Infectious Diseases. How can I help you?"
    }]
    st.session_state.current_chat_title = "New Chat"
    logger.info(f"Started new session: {st.session_state.session_id}")

# --- Backend API Call ---

def get_backend_response(prompt, session_id, uploaded_file):
    """Sends the prompt and optional file to the FastAPI backend."""
    files = None
    
    if uploaded_file:
        image_bytes = uploaded_file.getvalue()
        files = {"image": (uploaded_file.name, image_bytes, uploaded_file.type)}
    
    data = {
        "query": prompt,
        "session_id": session_id
    }
    
    try:
        with httpx.Client(timeout=600.0) as client:
            response = client.post(FASTAPI_SERVER_URL, data=data, files=files)
            response.raise_for_status()
            result = response.json()
            return result.get("response", "No response text found.")
            
    except httpx.HTTPStatusError as e:
        error_msg = f"HTTP error occurred: {e.response.status_code} - {e.response.text}"
        st.error(error_msg)
        logger.error(error_msg)
    except httpx.RequestError as e:
        error_msg = f"An error occurred while connecting to the server. Is it running? Error: {e}"
        st.error(error_msg)
        logger.error(error_msg)
    except Exception as e:
        error_msg = f"An unexpected error occurred: {str(e)}"
        st.error(error_msg)
        logger.error(error_msg)
        
    return None # Return None on failure

# --- App Layout ---

# Sidebar for chat history
with st.sidebar:
    st.title("Pathology SME")
    
    if st.button("Start New Chat", use_container_width=True):
        start_new_chat()
        
    st.divider()

    st.subheader("Previous Chats")
    chat_list = get_chat_list()
    for chat in chat_list:
        if st.button(chat["title"], key=chat["session_id"], use_container_width=True):
            load_chat_session(chat["session_id"])

# Initialize session state if this is the first run
if "session_id" not in st.session_state:
    start_new_chat()

# --- Main Chat Interface ---

st.title(st.session_state.current_chat_title)

# Display all chat messages from history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        # Check if this was a user prompt with an image
        if message["role"] == "user" and "image_bytes" in message:
            st.image(message["image_bytes"], width=200)
        
        st.markdown(message["content"], unsafe_allow_html=True)
        
        # Add a "copy" expander for assistant messages
        if message["role"] == "assistant":
            with st.expander("View/Copy Raw Text"):
                st.text_area(
                    "Raw Response", 
                    value=message["content"], 
                    height=150, 
                    key=f"copy_{uuid.uuid4()}",
                    label_visibility="collapsed",
                    disabled=True
                )

# --- Input Form (at the bottom of the page flow) ---
with st.form(key="chat_form", clear_on_submit=True):
    col1, col2 = st.columns([0.8, 0.2])
    
    with col1:
        prompt = st.text_input(
            "What is your question?", 
            placeholder="What is your question?", 
            label_visibility="collapsed"
        )
    
    with col2:
        uploaded_file = st.file_uploader(
            "Upload Image", 
            type=["png", "jpg", "jpeg"],
            label_visibility="collapsed"
        )
    
    submit_button = st.form_submit_button(label="Send")

# Handle form submission
if submit_button and prompt:
    # 1. Add user message to state
    user_message = {"role": "user", "content": prompt}
    if uploaded_file:
        user_message["image_bytes"] = uploaded_file.getvalue()
    st.session_state.messages.append(user_message)
    
    # 2. Get response from backend
    with st.spinner("Thinking..."):
        response_text = get_backend_response(
            prompt, 
            st.session_state.session_id, 
            uploaded_file
        )
    
    # 3. Add assistant message to state
    if response_text:
        assistant_message = {"role": "assistant", "content": response_text}
        st.session_state.messages.append(assistant_message)
    
    # 4. Save the updated chat history
    save_chat_session()
    
    # 5. Rerun the app
    # This will clear the form (due to clear_on_submit=True)
    # and redraw the chat with the new messages
    st.rerun()