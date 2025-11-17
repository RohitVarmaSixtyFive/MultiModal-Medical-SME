import streamlit as st
import streamlit.components.v1 as components
import httpx
import os
import json
import uuid
import logging
import sys
from pathlib import Path
from io import BytesIO
import asyncio
from typing import Generator
import dotenv

dotenv.load_dotenv()

HOST_IP = os.environ.get("HOST_IP", "localhost")
FASTAPI_STREAM_URL = f"http://{HOST_IP}:8080/chat/stream"
CHAT_HISTORY_DIR = Path("chat_sessions")

# Ensure chat history directory exists
CHAT_HISTORY_DIR.mkdir(exist_ok=True)

# --- Logger Setup ---
# Use basic logging setup since 'src.utils' might not be available
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    stream=sys.stdout)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="🔬 PathoGPT", 
    layout="wide", # Use wide layout for more space
    initial_sidebar_state="collapsed"
)

# --- Chat History Functions (Retained with minor path modification) ---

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
            # Use the last modification time for display sorting hint
            mod_time = os.path.getmtime(f)
            chat_list.append({
                "session_id": data.get("session_id"),
                "title": data.get("title", f.name),
                "mtime": mod_time
            })
        except json.JSONDecodeError:
            logger.warning(f"Could not read chat file: {f.name}")
    # Sort by mtime (most recent first)
    return sorted(chat_list, key=lambda x: x["mtime"], reverse=True)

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
            st.rerun() # Use rerun to update the main view immediately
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
    
    # Logic to auto-title the chat if it's still "New Chat" after some messages
    if title == "New Chat" and len(messages) > 1:
        # Find the first non-initial user message
        for msg in messages[1:]: 
            if msg["role"] == "user":
                title = msg["content"].strip().replace('\n', ' ')
                title = (title[:40] + "...") if len(title) > 40 else title
                break
    
    st.session_state.current_chat_title = title
    
    # Prepare messages for saving: convert image bytes back to string/base64 
    # or remove them to keep JSON clean and small, as we reload them only 
    # from the main UI's form, not history. For simplicity and robustness 
    # in this architecture, we'll strip 'image_bytes' from history saves.
    saveable_messages = []
    for msg in messages:
        saveable_msg = msg.copy()
        if "image_bytes" in saveable_msg:
            del saveable_msg["image_bytes"] # Do not save image data to chat JSON
        saveable_messages.append(saveable_msg)
    
    try:
        data = {
            "session_id": session_id,
            "title": title,
            "messages": saveable_messages # Save stripped list
        }
        filepath.write_text(json.dumps(data, indent=2))
        logger.info(f"Saved chat session: {session_id} with title: {title}")
    except Exception as e:
        logger.error(f"Failed to save chat {session_id}: {e}")

def delete_chat_session(session_id):
    """Deletes a specific chat session's JSON file."""
    filepath = CHAT_HISTORY_DIR / f"{session_id}.json"
    if filepath.exists():
        try:
            filepath.unlink() # Delete the file
            logger.info(f"Deleted chat session: {session_id}")
            # If the deleted session was the current one, start a new chat
            if session_id == st.session_state.session_id:
                start_new_chat() # This calls st.rerun()
            else:
                st.rerun() # Refresh sidebar if a non-current chat was deleted
        except Exception as e:
            logger.error(f"Failed to delete chat {session_id}: {e}")
            st.error(f"Could not delete chat: {e}")
    else:
        logger.warning(f"Attempted to delete non-existent file: {session_id}")
        st.rerun()

def start_new_chat():
    """Resets the session state to start a new chat."""
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = [{
        "role": "assistant", 
        "content": "Hello! I am your **AI Pathology SME**. I can help you with questions about histology, infectious diseases, and diagnostics. Feel free to upload an image and ask a question!"
    }]
    st.session_state.current_chat_title = "New Chat"
    logger.info(f"Started new session: {st.session_state.session_id}")
    st.rerun() # Rerun to display the new session immediately

# --- Backend API Call (Retained) ---
def get_backend_response_stream(prompt, session_id, uploaded_file):
    """Streams the prompt and optional file to the FastAPI backend."""
    files = None
    
    if uploaded_file:
        image_bytes = uploaded_file.getvalue()
        files = {"image": (uploaded_file.name, BytesIO(image_bytes), uploaded_file.type)}
    
    data = {
        "query": prompt,
        "session_id": session_id
    }
    
    try:
        with httpx.Client(timeout=600.0) as client:
            with client.stream("POST", FASTAPI_STREAM_URL, data=data, files=files) as response:
                response.raise_for_status()
                
                for line in response.iter_lines():
                    if line.startswith("data: "):
                        try:
                            event_data = json.loads(line[6:])  # Skip "data: " prefix
                            yield event_data
                        except json.JSONDecodeError:
                            continue
                            
    except httpx.HTTPStatusError as e:
        error_msg = f"HTTP error occurred: {e.response.status_code} - {e.response.text}"
        st.error(error_msg)
        logger.error(error_msg)
        yield {"type": "error", "message": error_msg}
    except httpx.RequestError as e:
        error_msg = f"An error occurred while connecting to the server. Is it running? Error: {e}"
        st.error(error_msg)
        logger.error(error_msg)
        yield {"type": "error", "message": error_msg}
    except Exception as e:
        error_msg = f"An unexpected error occurred: {str(e)}"
        st.error(error_msg)
        logger.error(error_msg)
        yield {"type": "error", "message": error_msg}

def submit_feedback_to_backend(session_id: str, query: str, response: str, feedback_score: int, feedback_comment: str = ""):
    """Submit feedback to the backend API."""
    try:
        feedback_data = {
            "session_id": session_id,
            "query": query,
            "response": response,
            "feedback_score": feedback_score,
            "feedback_comment": feedback_comment
        }
        
        response = httpx.post(
            f"http://{HOST_IP}:8080/feedback", 
            json=feedback_data,
            timeout=30.0
        )
        response.raise_for_status()
        return response.json()
        
    except Exception as e:
        st.error(f"Error submitting feedback: {e}")
        return {"success": False, "message": str(e)}

# Node display names for better UX
NODE_DISPLAY_NAMES = {
    "generate_standalone_query": "🔄 Understanding your query...",
    "agent_router": "🧭 Planning the response...",
    "retrieve_context": "📚 Searching knowledge base...",
    "multi_step_reasoning": "🧠 Analyzing step-by-step...",
    "generate_answer": "✍️ Generating answer...",
    "chat": "💬 Processing chat...",
    "format_answer": "🎨 Formatting response...",
    "send_email": "📧 Sending email...",
    "export_document": "📄 Exporting document..."
}

# --- UI Layout and Logic ---

# Initialize session state if this is the first run
if "session_id" not in st.session_state:
    start_new_chat()

## Sidebar for chat history 📚
with st.sidebar:
    st.markdown("# 🔬 PathoGPT")
    st.markdown("---")
    
    # New Chat Button
    if st.button("Start New Chat", use_container_width=True, type="primary"):
        start_new_chat()
        
    st.markdown("### Recent Sessions")
    
    chat_list = get_chat_list()
    # Use a scrollable container for a cleaner history list
    with st.container(height=750):
        if chat_list:
            for chat in chat_list:
                # Highlight the current chat session
                is_current = chat["session_id"] == st.session_state.session_id
                
                with st.expander(
                    chat["title"], 
                    expanded=is_current, # Expand the current chat session
                ):
                    
                    # Display the load button first
                    load_col, delete_col = st.columns([3, 1])
                    
                    with load_col:
                         if st.button(
                            "Load Chat", 
                            key=f"load_sidebar_{chat['session_id']}",
                            use_container_width=True,
                            type="primary" if is_current else "secondary"
                        ):
                            load_chat_session(chat["session_id"])
                    
                    with delete_col:
                        # Add a delete button
                        if st.button(
                            "🗑️", 
                            key=f"delete_sidebar_{chat['session_id']}",
                            help="Delete this chat session permanently",
                            use_container_width=True,
                        ):
                            delete_chat_session(chat["session_id"])
                # Use st.expander or st.button with custom styling for better look
                # if st.button(
                #     chat["title"], 
                #     key=f"sidebar_{chat['session_id']}",
                #     use_container_width=True,
                #     # Conditional style for the current session
                #     help="Click to load this chat session",
                # ):
                #     load_chat_session(chat["session_id"])
        else:
            st.info("No previous chats found.")

## Main Chat Interface
st.markdown("# ")
st.markdown("# 🔬 PathoGPT")
# Custom CSS for sticky footer (a common modern chat design pattern)

st.markdown("""
<style>

    /* MAIN LAYOUT --------------------------------------------------------- */
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 0 !important;
        max-width: 900px;
        margin: auto;
    }

    /* SIDEBAR ------------------------------------------------------------- */
    [data-testid="stSidebar"] {
        background: #111 !important;
        color: white !important;
    }
    [data-testid="stSidebar"] * {
        color: white !important;
    }

    /* CHAT BUBBLES -------------------------------------------------------- */
    .chat-message {
        padding: 12px 16px;
        border-radius: 16px;
        margin-bottom: 12px;
        max-width: 85%;
        font-size: 1rem;
        line-height: 1.5;
    }
    .user-bubble {
        background:#0084ff;
        color: white;
        margin-left:auto;
        border-bottom-right-radius: 4px;
    }
    .assistant-bubble {
        background:#f1f0f0;
        color:black;
        border-bottom-left-radius: 4px;
    }

    /* IMAGE PREVIEW ------------------------------------------------------- */
    .image-preview-box {
        margin-top: 6px;
        margin-bottom: 10px;
        background:#fafafa;
        padding:6px;
        border-radius:12px;
        border:1px solid #ddd;
        width:180px;
    }
    .image-preview-box img {
        border-radius:10px;
    }

    /* FIXED INPUT BAR ----------------------------------------------------- */
    .input-bar {
        position:fixed;
        bottom:0;
        left:0;
        right:0;
        padding: 10px 20px;
        background:white;
        border-top:1px solid #ddd;
        z-index:999;
    }

    .input-inner {
        display:flex;
        gap:10px;
        align-items:center;
        justify-content:center;
        max-width:900px;
        margin:auto;
    }

    /* Make chat scroll nicely */
    .main-container {
        padding-bottom:120px !important;
    }

    /* --- MODIFIED: Feedback Buttons --- */
    button[title="This response was helpful"],
    button[title="This response needs improvement"] {
        background: none !important;
        border: none !important;
        font-size: 1.1rem;
        padding: 0 !important;
        margin: 0 !important;
        color: #888; /* Lighter default color */
        transform: scale(1.0);
        transition: transform 0.2s ease, color 0.2s ease;
    }
    button[title="This response was helpful"]:hover {
        color: #0084ff; /* Blue on hover */
        transform: scale(1.2);
    }
    button[title="This response was helpful"]:active {
        transform: scale(1.0); /* Click effect */
    }
    button[title="This response needs improvement"]:hover {
        color: #ff4b4b; /* Red on hover */
        transform: scale(1.2);
    }
    button[title="This response needs improvement"]:active {
        transform: scale(1.0); /* Click effect */
    }
    /* Remove extra padding from a button's parent column */
    [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="stBlock"] > div[data-testid="stButton"] {
        padding-left: 0 !important;
    }

    /* --- MODIFIED: File Uploader --- */
    [data-testid="stFileUploader"] button[kind="secondary"] {
        font-size: 0; /* Hide "Browse files" text */
        width: 38.4px; /* Match text input height */
        height: 38.4px; /* Match text input height */
        padding: 0;
        line-height: 38.4px; /* Center icon vertically */
    }
    [data-testid="stFileUploader"] button[kind="secondary"]::before {
        content: "📎"; /* Add paperclip icon */
        font-size: 1.2rem; /* Make icon visible */
        color: #555;
    }
    [data-testid="stFileUploader"] button[kind="secondary"]:hover::before {
        color: #0084ff;
    }
    /* Hide the "No file selected" or "filename.jpg" text */
    [data-testid="stFileUploader"] [data-testid="stText"] {
        display: none;
    }


</style>
""", unsafe_allow_html=True)



st.header(st.session_state.current_chat_title)

for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"], avatar="🥼" if message["role"] == "assistant" else "👤"):
        
        # Display the image if it exists (only from the current session's user inputs)
        if message["role"] == "user" and "image_bytes" in message:
            try:
                st.image(BytesIO(message["image_bytes"]), caption="Uploaded Image", width=300)
            except Exception as e:
                st.warning(f"Could not display uploaded image. Error: {e}")

        st.markdown(message["content"])
        
        if message["role"] == "assistant" and i > 1:
            col1, col2, col3, col4 = st.columns([1, 1, 4, 5])
            
            with col1:
                if st.button("👍", key=f"thumbs_up_{i}", help="This response was helpful"):
                    user_query = ""
                    if st.session_state.messages[i-1]["role"] == "user":
                        user_query = st.session_state.messages[i-1]["content"]
                    
                        result = submit_feedback_to_backend(
                            session_id=st.session_state.session_id,
                            query=user_query,
                            response=message["content"],
                            feedback_score=1
                        )
                        
                        if result.get("success"):
                            st.session_state[f"show_feedback_success_{i}"] = True
            
            with col2:
                if st.button("👎", key=f"thumbs_down_{i}", help="This response needs improvement"):
                    user_query = ""
                    if st.session_state.messages[i-1]["role"] == "user":
                        user_query = st.session_state.messages[i-1]["content"]
                        st.session_state[f"show_feedback_form_{i}"] = True

            with col3:
                clicked = st.button("📋 Copy Response", key=f"copy_btn_{i}")

                if clicked:
                    st.session_state[f"pending_copy_{i}"] = True
            
            if st.session_state.get(f"show_feedback_success_{i}", False):
                st.success("Thank you for your positive feedback!")

            if st.session_state.get(f"show_feedback_form_{i}", False):
                with st.expander("💬 Tell us how we can improve", expanded=True):
                    feedback_comment = st.text_area(
                        "What could be better about this response?",
                        key=f"feedback_comment_{i}",
                        placeholder="Please describe what was wrong or how we could improve this response..."
                    )
                    
                    col_submit, col_cancel = st.columns(2)
                    
                    with col_submit:
                        if st.button("Submit Feedback", key=f"submit_feedback_{i}"):
                            user_query = ""
                            if i > 0 and st.session_state.messages[i-1]["role"] == "user":
                                user_query = st.session_state.messages[i-1]["content"]
                            
                            result = submit_feedback_to_backend(
                                session_id=st.session_state.session_id,
                                query=user_query,
                                response=message["content"],
                                feedback_score=-1,
                                feedback_comment=feedback_comment
                            )
                            
                            if result.get("success"):
                                st.session_state[f"show_feedback_form_{i}"] = False
                                st.session_state[f"show_feedback_recv_{i}"] = True
                                st.rerun()
                    
                    with col_cancel:
                        if st.button("Cancel", key=f"cancel_feedback_{i}"):
                            st.session_state[f"show_feedback_form_{i}"] = False
                            st.rerun()
            
            if st.session_state.get(f"show_feedback_recv_{i}", False):
                st.success("Thank you for your feedback! We'll use it to improve the system.")
            

            if st.session_state.get(f"pending_copy_{i}", False):
                components.html(
                    f"""
                    <script>
                        navigator.clipboard.writeText({json.dumps(message["content"])});
                        window.parent.document.dispatchEvent(new Event("copy_done_{i}"));
                    </script>
                    """,
                    height=0,
                    width=0,
                )

                st.session_state[f"pending_copy_{i}"] = False
                st.success("✔ Copied!")


# --- Input Form (Modern Sticky Footer) ---
# Use a custom div for the sticky footer
with st.container():
    st.markdown('<div class="fixed-bottom-bar">', unsafe_allow_html=True)
    
    # Use st.form for input grouping and clearing
    with st.form(key="chat_form", clear_on_submit=True):
        
        col1, col2 = st.columns([0.85, 0.15])
        
        with col1:
            prompt = st.text_area(
                "Ask a question or provide context...", 
                placeholder="Ask a question about pathology or upload an image for analysis.",
                label_visibility="collapsed",
            )
        
        with col2:
            # A cleaner, more focused submit button
            submit_button = st.form_submit_button(
                label="Send",
                type="primary",
                help="Click to send your query to the AI agent.",
            )

        uploaded_file = st.file_uploader(
            "Upload an Image (PNG/JPG)", 
            type=["png", "jpg", "jpeg"],
            label_visibility="collapsed",
            help="Upload a histology slide or related image."
        )
        

    st.markdown('</div>', unsafe_allow_html=True) # Close the sticky footer div

# Handle form submission logic
if submit_button and prompt:
    # 1. Add user message to state
    user_message = {"role": "user", "content": prompt}
    if uploaded_file:
        user_message["image_bytes"] = uploaded_file.getvalue()
    st.session_state.messages.append(user_message)
    
    # 2. Stream response from backend with progress updates
    with st.chat_message("assistant", avatar="🩺"):
        # Create placeholder for progress updates
        progress_placeholder = st.empty()
        response_placeholder = st.empty()
        
        response_text = None
        agent_title = None
        current_node = ""
        
        for event in get_backend_response_stream(prompt, st.session_state.session_id, uploaded_file):
            if event["type"] == "node":
                current_node = event["node"]
                display_name = NODE_DISPLAY_NAMES.get(current_node, f"Processing: {current_node}")
                progress_placeholder.info(display_name)
                
            elif event["type"] == "response":
                response_text = event["content"]
                agent_title = event.get("title", "")
                progress_placeholder.empty()  # Clear progress message
                response_placeholder.markdown(response_text)
                
            elif event["type"] == "error":
                progress_placeholder.empty()
                response_placeholder.error(f"Error: {event['message']}")
                response_text = f"Error: {event['message']}"
    
    # 3. Add assistant message to state
    if response_text:
        assistant_message = {"role": "assistant", "content": response_text}
        st.session_state.messages.append(assistant_message)
        
        # Update chat title with agent-assigned title (only for first query)
        if agent_title and st.session_state.current_chat_title == "New Chat":
            st.session_state.current_chat_title = agent_title
    else:
        st.session_state.messages.append({
            "role": "assistant", 
            "content": "I apologize, an error occurred and I could not get a response from the backend server."
        })
    
    # 4. Save the updated chat history
    save_chat_session()
    
    # 5. Rerun the app to update the chat history
    st.rerun()