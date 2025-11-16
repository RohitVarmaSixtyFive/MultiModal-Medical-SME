import os
import json
import csv
import uuid
from datetime import datetime
from typing import Dict, Any, Optional
from pathlib import Path

class FeedbackCollector:
    """Handles collection and storage of user feedback for system improvement."""
    
    def __init__(self, feedback_dir: str = "data/feedback"):
        self.feedback_dir = Path(feedback_dir)
        self.feedback_dir.mkdir(exist_ok=True)
        
        # Initialize feedback files
        self.feedback_json_path = self.feedback_dir / "feedback_data.json"
    
    def collect_feedback(
        self,
        session_id: str,
        query: str,
        response: str,
        feedback_score: int,  # 1 for thumbs up, -1 for thumbs down
        feedback_comment: Optional[str] = None,
        task_type: Optional[str] = None,
        explanation_depth: Optional[str] = None
    ) -> str:
        """
        Collect and store user feedback.
        
        Returns:
            feedback_id: Unique identifier for this feedback entry
        """
        feedback_id = str(uuid.uuid4())
        timestamp = datetime.now().isoformat()
        
        feedback_entry = {
            "feedback_id": feedback_id,
            "timestamp": timestamp,
            "session_id": session_id,
            "query": query,
            "response": response,
            "feedback_score": feedback_score,
            "feedback_comment": feedback_comment,
            "task_type": task_type,
            "explanation_depth": explanation_depth
        }
        
        # Store in JSON format (for structured analysis)
        self._store_json_feedback(feedback_entry)
        
        return feedback_id
    
    def _store_json_feedback(self, feedback_entry: Dict[str, Any]):
        """Store feedback in JSON format."""
        try:
            if self.feedback_json_path.exists():
                with open(self.feedback_json_path, 'r', encoding='utf-8') as f:
                    feedback_data = json.load(f)
            else:
                feedback_data = []
            
            feedback_data.append(feedback_entry)
            
            with open(self.feedback_json_path, 'w', encoding='utf-8') as f:
                json.dump(feedback_data, f, indent=2, ensure_ascii=False)
                
        except Exception as e:
            print(f"Error storing JSON feedback: {e}")
    
    def get_feedback_stats(self) -> Dict[str, Any]:
        """Get basic statistics about collected feedback."""
        try:
            if not self.feedback_json_path.exists():
                return {"total_feedback": 0, "positive_feedback": 0, "negative_feedback": 0}
            
            with open(self.feedback_json_path, 'r', encoding='utf-8') as f:
                feedback_data = json.load(f)
            
            total_feedback = len(feedback_data)
            positive_feedback = sum(1 for entry in feedback_data if entry["feedback_score"] == 1)
            negative_feedback = sum(1 for entry in feedback_data if entry["feedback_score"] == -1)
            
            return {
                "total_feedback": total_feedback,
                "positive_feedback": positive_feedback,
                "negative_feedback": negative_feedback,
                "positive_rate": positive_feedback / total_feedback if total_feedback > 0 else 0
            }
        except Exception as e:
            print(f"Error getting feedback stats: {e}")
            return {"total_feedback": 0, "positive_feedback": 0, "negative_feedback": 0}
        