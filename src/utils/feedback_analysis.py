import os
import sys
import json
import pandas as pd
from pathlib import Path
from collections import Counter

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

def analyze_feedback():
    """Analyze collected user feedback to identify improvement areas."""
    
    feedback_path = Path(project_root) / "data" / "feedback" / "feedback_data.json"
    
    if not feedback_path.exists():
        print("No feedback data found.")
        return
    
    # Load feedback data
    with open(feedback_path, 'r', encoding='utf-8') as f:
        feedback_data = json.load(f)
    
    if not feedback_data:
        print("No feedback entries found.")
        return
    
    df = pd.DataFrame(feedback_data)
    
    print("=== FEEDBACK ANALYSIS REPORT ===\n")
    
    # Overall statistics
    total_feedback = len(df)
    positive_feedback = len(df[df['feedback_score'] == 1])
    negative_feedback = len(df[df['feedback_score'] == -1])
    positive_rate = positive_feedback / total_feedback * 100
    
    print(f"Total Feedback Entries: {total_feedback}")
    print(f"Positive Feedback: {positive_feedback} ({positive_rate:.1f}%)")
    print(f"Negative Feedback: {negative_feedback} ({100-positive_rate:.1f}%)")
    print()
    
    # Feedback by task type
    if 'task_type' in df.columns:
        print("=== FEEDBACK BY TASK TYPE ===")
        task_feedback = df.groupby('task_type').agg({
            'feedback_score': ['count', 'mean']
        }).round(2)
        task_feedback.columns = ['Total', 'Avg_Score']
        print(task_feedback)
        print()
    
    # Feedback by explanation depth
    if 'explanation_depth' in df.columns:
        print("=== FEEDBACK BY EXPLANATION DEPTH ===")
        depth_feedback = df.groupby('explanation_depth').agg({
            'feedback_score': ['count', 'mean']
        }).round(2)
        depth_feedback.columns = ['Total', 'Avg_Score']
        print(depth_feedback)
        print()
    
    # Common themes in negative feedback
    negative_df = df[df['feedback_score'] == -1]
    if len(negative_df) > 0 and 'feedback_comment' in negative_df.columns:
        print("=== NEGATIVE FEEDBACK COMMENTS ===")
        comments = negative_df['feedback_comment'].dropna()
        for i, comment in enumerate(comments, 1):
            print(f"{i}. {comment}")
        print()
    
    # Identify problematic queries
    print("=== QUERIES WITH NEGATIVE FEEDBACK ===")
    problematic_queries = negative_df['query'].value_counts().head(5)
    for query, count in problematic_queries.items():
        print(f"({count}x) {query[:100]}...")
    print()
    
    # Save summary report
    report_path = Path(project_root) / "data" / "feedback" / "feedback_analysis.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"Feedback Analysis Report\n")
        f.write(f"Generated: {pd.Timestamp.now()}\n\n")
        f.write(f"Total Feedback: {total_feedback}\n")
        f.write(f"Positive Rate: {positive_rate:.1f}%\n\n")
        f.write(f"Task Type Performance:\n{task_feedback}\n\n")
        f.write(f"Explanation Depth Performance:\n{depth_feedback}\n")
    
    print(f"Detailed analysis saved to: {report_path}")

if __name__ == "__main__":
    analyze_feedback()