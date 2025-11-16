import os
import sys
import uvicorn
import logging
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
import base64
from contextlib import asynccontextmanager
import json
from typing import Optional, List
from langchain_core.messages import HumanMessage
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.responses import StreamingResponse
import asyncio
import dotenv

dotenv.load_dotenv()

project_root = os.path.abspath(os.path.dirname(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from src.agent.graph import get_langgraph_agent
except ImportError as e:
    print(f"Failed to import modules: {e}")
    sys.exit(1)

try:
    from src.utils import logger
except ImportError:
    print("Error: Logger utility not found.")
    sys.exit(1)
logger = logging.getLogger(__name__)

from src.utils.feedback_collector import FeedbackCollector

feedback_collector = FeedbackCollector()

static_images_dir = os.path.join(project_root, "data", "processed", "images")

app_state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("API Lifespan: Startup...")
    app_state["agent"] = get_langgraph_agent()
    logger.info("API Lifespan: LangGraph agent compiled.")
    yield
    logger.info("API Lifespan: Shutdown...")
    pass

app = FastAPI(lifespan=lifespan)

if os.path.exists(static_images_dir):
    app.mount(
        "/static/images",
        StaticFiles(directory=static_images_dir),
        name="static_images"
    )
    logger.info(f"Mounted static images directory at: {static_images_dir}")
else:
    logger.warning(f"Static images directory not found, skipping mount: {static_images_dir}")

class ChatResponse(BaseModel):
    response: str

@app.post("/chat", response_model=ChatResponse)
async def chat(
    query: str = Form(...),
    session_id: str = Form(...),
    image: Optional[UploadFile] = File(None)
):
    langgraph_agent = app_state["agent"]
    configurable = {"configurable": {"thread_id": session_id}}

    image_base64 = None
    
    try:
        if image:
            logger.info(f"Processing query with image for session: {session_id}")
            image_bytes = await image.read()
            image_base64 = base64.b64encode(image_bytes).decode('utf-8')
            user_message = HumanMessage(content=[
                {"type": "text", "text": query},
                {"type": "image_url", "image_url": f"data:image/jpeg;base64,{image_base64}"}
            ])
        else:
            logger.info(f"Processing text-only query for session: {session_id}")
            user_message = HumanMessage(content=[
                {"type": "text", "text": query},
            ])
        
        # The input to ainvoke is a dictionary matching the AgentState
        # We are adding one new message to the list.
        input_messages = {"messages": [user_message], "image_base64": image_base64}
        
        final_state = await langgraph_agent.ainvoke(input_messages, configurable)
        
        response_text = ""
        title = ""
        # Check that the final state has the messages we expect
        if final_state and "messages" in final_state and final_state["messages"]:
            # The final answer is the last message in the state list
            response_text = final_state["messages"][-1].content
            title = final_state.get("title", "")
        
        if not response_text:
             logger.warning("Agent finished with no response text.")
             response_text = "I'm sorry, I encountered an issue and couldn't generate a response."

        return ChatResponse(response=response_text)

    except Exception as e:
        logger.error(f"Error in /chat endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"An internal server error occurred: {e}")

# Add new streaming endpoint
@app.post("/chat/stream")
async def chat_stream(
    query: str = Form(...),
    session_id: str = Form(...),
    image: Optional[UploadFile] = File(None)
):
    """Stream agent execution progress and final response."""
    langgraph_agent = app_state["agent"]
    configurable = {"configurable": {"thread_id": session_id}}

    
    async def generate():
        image_base64 = None
        try:
            if image:
                logger.info(f"Processing query with image for session: {session_id}")
                image_bytes = await image.read()
                image_base64 = base64.b64encode(image_bytes).decode('utf-8')
                user_message = HumanMessage(content=[
                    {"type": "text", "text": query},
                    {"type": "image_url", "image_url": f"data:image/jpeg;base64,{image_base64}"}
                ])
            else:
                logger.info(f"Processing text-only query for session: {session_id}")
                user_message = HumanMessage(content=[
                    {"type": "text", "text": query},
                ])
            
            input_messages = {"messages": [user_message], "image_base64": image_base64}
            
            # Stream node execution
            async for event in langgraph_agent.astream(input_messages, configurable):
                # Send node progress updates
                for node_name, node_state in event.items():
                    yield f"data: {json.dumps({'type': 'node', 'node': node_name})}\n\n"
                    await asyncio.sleep(0.1)  # Small delay for UI updates
            
            # Get final state
            final_state = await langgraph_agent.aget_state(configurable)
            
            response_text = ""
            title = ""
            if final_state and final_state.values and "messages" in final_state.values:
                response_text = final_state.values["messages"][-1].content
                title = final_state.values.get("title", "")
            
            if not response_text:
                response_text = "I'm sorry, I encountered an issue and couldn't generate a response."
            
            # Send final response
            yield f"data: {json.dumps({'type': 'response', 'content': response_text, 'title': title})}\n\n"
            
        except Exception as e:
            logger.error(f"Error in /chat/stream endpoint: {e}", exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
    
    return StreamingResponse(generate(), media_type="text/event-stream")

@app.get("/download/{filename}")
async def download_file(filename: str):
    """Download exported documents."""
    file_path = os.path.join("data/exports", filename)
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    
    # Determine media type
    if filename.endswith('.docx'):
        media_type = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
    elif filename.endswith('.pptx'):
        media_type = 'application/vnd.openxmlformats-officedocument.presentationml.presentation'
    elif filename.endswith('.pdf'):
        media_type = 'application/pdf'
    else:
        media_type = 'application/octet-stream'
    
    return FileResponse(
        path=file_path,
        media_type=media_type,
        filename=filename
    )

class FeedbackRequest(BaseModel):
    session_id: str
    query: str
    response: str
    feedback_score: int  # 1 for positive, -1 for negative
    feedback_comment: Optional[str] = None
    task_type: Optional[str] = None
    explanation_depth: Optional[str] = None

class FeedbackResponse(BaseModel):
    success: bool
    feedback_id: Optional[str] = None
    message: str

@app.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(feedback: FeedbackRequest):
    """Submit user feedback for system improvement."""
    try:
        feedback_id = feedback_collector.collect_feedback(
            session_id=feedback.session_id,
            query=feedback.query,
            response=feedback.response,
            feedback_score=feedback.feedback_score,
            feedback_comment=feedback.feedback_comment,
            task_type=feedback.task_type,
            explanation_depth=feedback.explanation_depth
        )
        
        logger.info(f"Feedback collected: {feedback_id} (score: {feedback.feedback_score})")
        
        return FeedbackResponse(
            success=True,
            feedback_id=feedback_id,
            message="Thank you for your feedback!"
        )
        
    except Exception as e:
        logger.error(f"Error collecting feedback: {e}", exc_info=True)
        return FeedbackResponse(
            success=False,
            message="Error submitting feedback. Please try again."
        )

@app.get("/feedback/stats")
async def get_feedback_stats():
    """Get feedback statistics for monitoring."""
    try:
        stats = feedback_collector.get_feedback_stats()
        return stats
    except Exception as e:
        logger.error(f"Error getting feedback stats: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Error retrieving feedback statistics")


if __name__ == "__main__":
    print("Starting main FastAPI server on http://localhost:8080")
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=False)