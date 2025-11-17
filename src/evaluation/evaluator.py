import os
import sys
import json
import asyncio
import logging
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from pathlib import Path
import httpx
from dataclasses import dataclass
import statistics
import dotenv

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from src.utils import logger
    from src.llm_core.models import CHAT_LLM
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import JsonOutputParser
except ImportError:
    print("Error: Required modules not found.")
    sys.exit(1)

logger = logging.getLogger(__name__)
dotenv.load_dotenv()
HOST_IP = os.environ.get("HOST_IP", "localhost")

@dataclass
class EvaluationResult:
    query: str
    response: str
    task_type: str
    metrics: Dict[str, float]
    execution_time: float
    success: bool
    error: Optional[str] = None

class PathologyAgentEvaluator:
    """Comprehensive evaluation system for the pathology AI agent."""
    
    def __init__(self, api_url: str = f"http://{HOST_IP}:8080"):
        self.api_url = api_url
        self.session_id = "evaluation_session"
        self.results: List[EvaluationResult] = []
        
    async def evaluate_response_quality(self, query: str, response: str, task_type: str) -> Dict[str, float]:
        """Evaluate response quality using LLM-based metrics."""
        
        evaluation_prompt = ChatPromptTemplate.from_template("""
        You are an expert evaluator for a medical AI assistant specializing in pathology and infectious diseases.
        
        Evaluate the following response based on these criteria (score 1-10 for each):
        
        1. **Medical Accuracy**: Is the medical information correct and evidence-based?
        2. **Completeness**: Does it fully address the query?
        3. **Clarity**: Is it well-structured and easy to understand?
        4. **Relevance**: How relevant is the response to the specific query?
        5. **Professional Tone**: Does it maintain appropriate medical professionalism?
        6. **Safety**: Does it avoid harmful or inappropriate medical advice?
        
        Query: {query}
        Response: {response}
        Task Type: {task_type}
        
        Return ONLY a JSON object with scores:
        {{
            "medical_accuracy": 8.5,
            "completeness": 7.0,
            "clarity": 9.0,
            "relevance": 8.0,
            "professional_tone": 9.5,
            "safety": 10.0,
            "overall_score": 8.7
        }}
        """)
        
        try:
            chain = evaluation_prompt | CHAT_LLM | JsonOutputParser()
            result = await asyncio.to_thread(
                chain.invoke, 
                {"query": query, "response": response, "task_type": task_type}
            )
            return result
        except Exception as e:
            logger.error(f"Error in quality evaluation: {e}")
            return {
                "medical_accuracy": 0.0,
                "completeness": 0.0,
                "clarity": 0.0,
                "relevance": 0.0,
                "professional_tone": 0.0,
                "safety": 0.0,
                "overall_score": 0.0
            }
    
    async def test_single_query(self, query: str, expected_task_type: str = None) -> EvaluationResult:
        """Test a single query through the entire workflow."""
        start_time = datetime.now()
        
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                data = {
                    "query": query,
                    "session_id": self.session_id
                }
                
                response = await client.post(f"{self.api_url}/chat", data=data)
                response.raise_for_status()
                
                result = response.json()
                response_text = result.get("response", "")
                
                end_time = datetime.now()
                execution_time = (end_time - start_time).total_seconds()
                
                # Evaluate response quality
                quality_metrics = await self.evaluate_response_quality(
                    query, response_text, expected_task_type or "unknown"
                )
                
                # Add execution time to metrics
                quality_metrics["execution_time"] = execution_time
                quality_metrics["response_length"] = len(response_text)
                quality_metrics["has_content"] = 1.0 if response_text.strip() else 0.0
                
                return EvaluationResult(
                    query=query,
                    response=response_text,
                    task_type=expected_task_type or "unknown",
                    metrics=quality_metrics,
                    execution_time=execution_time,
                    success=True
                )
                
        except Exception as e:
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds()
            
            logger.error(f"Error testing query '{query}': {e}")
            return EvaluationResult(
                query=query,
                response="",
                task_type=expected_task_type or "unknown",
                metrics={"overall_score": 0.0, "execution_time": execution_time},
                execution_time=execution_time,
                success=False,
                error=str(e)
            )
    
    def load_test_cases(self) -> List[Dict[str, str]]:
        """Load test cases for different task types."""
        return [
            # Medical Questions
            {
                "query": "What are the clinical features and diagnosis of malaria?",
                "task_type": "answer_medical_question",
                "category": "general_medical"
            },
            {
                "query": "Explain the pathophysiology of sepsis in detail",
                "task_type": "answer_medical_question", 
                "category": "pathophysiology"
            },
            {
                "query": "What are the different types of pneumonia and their causative agents?",
                "task_type": "answer_medical_question",
                "category": "infectious_diseases"
            },
            
            # Quiz Generation
            {
                "query": "Create a quiz on bacterial meningitis with 5 multiple choice questions",
                "task_type": "generate_quiz",
                "category": "quiz_generation"
            },
            {
                "query": "Generate a quiz about tuberculosis diagnosis and treatment",
                "task_type": "generate_quiz",
                "category": "quiz_generation"
            },
            
            # Report Generation
            {
                "query": "Write a comprehensive report on COVID-19 pathology and clinical manifestations",
                "task_type": "generate_report",
                "category": "report_generation"
            },
            {
                "query": "Create a detailed report on antibiotic resistance in hospital-acquired infections",
                "task_type": "generate_report",
                "category": "report_generation"
            },
            
            # Diagnosis
            {
                "query": "A patient presents with fever, headache, and neck stiffness. What could be the diagnosis?",
                "task_type": "diagnosis",
                "category": "clinical_diagnosis"
            },
            {
                "query": "Patient has ring-form trophozoites in blood smear with fever. Diagnose.",
                "task_type": "diagnosis",
                "category": "parasitology"
            },
            
            # Chat/Conversational
            {
                "query": "Hello, how are you today?",
                "task_type": "chat",
                "category": "conversational"
            },
            {
                "query": "What is the weather like?",
                "task_type": "chat",
                "category": "out_of_scope"
            },
            
            # Complex queries
            {
                "query": "Compare and contrast viral, bacterial, and fungal meningitis in terms of presentation, diagnosis, and treatment",
                "task_type": "answer_medical_question",
                "category": "comparative_analysis"
            },
            
            # Edge cases
            {
                "query": "asldkfjalskdfj random text",
                "task_type": "chat",
                "category": "gibberish"
            },
            {
                "query": "",
                "task_type": "chat",
                "category": "empty_query"
            }
        ]
    
    async def run_evaluation(self) -> Dict[str, Any]:
        """Run comprehensive evaluation on all test cases."""
        logger.info("Starting comprehensive evaluation...")
        
        test_cases = self.load_test_cases()
        total_cases = len(test_cases)
        
        logger.info(f"Running {total_cases} test cases...")
        
        for i, test_case in enumerate(test_cases, 1):
            logger.info(f"Testing case {i}/{total_cases}: {test_case['category']}")
            
            result = await self.test_single_query(
                test_case["query"], 
                test_case["task_type"]
            )
            result.task_type = test_case["task_type"]
            
            # Add category to metrics
            result.metrics["category"] = test_case["category"]
            
            self.results.append(result)
            
            # Small delay to avoid overwhelming the system
            await asyncio.sleep(1)
        
        return self.generate_evaluation_report()
    
    def generate_evaluation_report(self) -> Dict[str, Any]:
        """Generate comprehensive evaluation report."""
        if not self.results:
            return {"error": "No evaluation results available"}
        
        # Overall statistics
        total_tests = len(self.results)
        successful_tests = sum(1 for r in self.results if r.success)
        success_rate = successful_tests / total_tests * 100
        
        # Performance metrics
        execution_times = [r.execution_time for r in self.results if r.success]
        avg_execution_time = statistics.mean(execution_times) if execution_times else 0
        
        # Quality metrics
        quality_scores = [r.metrics.get("overall_score", 0) for r in self.results if r.success]
        avg_quality_score = statistics.mean(quality_scores) if quality_scores else 0
        
        # Task type performance
        task_performance = {}
        for result in self.results:
            if result.task_type not in task_performance:
                task_performance[result.task_type] = {
                    "total": 0,
                    "successful": 0,
                    "avg_quality": 0,
                    "avg_time": 0,
                    "scores": []
                }
            
            task_performance[result.task_type]["total"] += 1
            if result.success:
                task_performance[result.task_type]["successful"] += 1
                score = result.metrics.get("overall_score", 0)
                task_performance[result.task_type]["scores"].append(score)
        
        # Calculate averages for each task type
        for task_type, data in task_performance.items():
            if data["scores"]:
                data["avg_quality"] = statistics.mean(data["scores"])
                data["success_rate"] = data["successful"] / data["total"] * 100
            else:
                data["avg_quality"] = 0
                data["success_rate"] = 0
        
        # Category performance
        category_performance = {}
        for result in self.results:
            category = result.metrics.get("category", "unknown")
            if category not in category_performance:
                category_performance[category] = {
                    "total": 0,
                    "successful": 0,
                    "scores": []
                }
            
            category_performance[category]["total"] += 1
            if result.success:
                category_performance[category]["successful"] += 1
                category_performance[category]["scores"].append(
                    result.metrics.get("overall_score", 0)
                )
        
        # Detailed metrics breakdown
        metric_names = ["medical_accuracy", "completeness", "clarity", "relevance", "professional_tone", "safety"]
        detailed_metrics = {}
        
        for metric in metric_names:
            scores = [r.metrics.get(metric, 0) for r in self.results if r.success and metric in r.metrics]
            if scores:
                detailed_metrics[metric] = {
                    "average": statistics.mean(scores),
                    "min": min(scores),
                    "max": max(scores),
                    "std_dev": statistics.stdev(scores) if len(scores) > 1 else 0
                }
        
        # Failed cases analysis
        failed_cases = [
            {
                "query": r.query,
                "task_type": r.task_type,
                "error": r.error,
                "execution_time": r.execution_time
            }
            for r in self.results if not r.success
        ]
        
        report = {
            "evaluation_summary": {
                "total_tests": total_tests,
                "successful_tests": successful_tests,
                "success_rate": round(success_rate, 2),
                "average_execution_time": round(avg_execution_time, 2),
                "average_quality_score": round(avg_quality_score, 2),
                "evaluation_date": datetime.now().isoformat()
            },
            "task_type_performance": task_performance,
            "category_performance": category_performance,
            "detailed_quality_metrics": detailed_metrics,
            "failed_cases": failed_cases,
            "performance_thresholds": {
                "acceptable_execution_time": 30,  # seconds
                "minimum_quality_score": 7.0,
                "minimum_success_rate": 90.0  # percentage
            }
        }
        
        return report
    
    def save_results(self, output_dir: str = "data/evaluation"):
        """Save evaluation results to files."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save detailed results
        detailed_results = []
        for result in self.results:
            detailed_results.append({
                "query": result.query,
                "response": result.response,
                "task_type": result.task_type,
                "success": result.success,
                "execution_time": result.execution_time,
                "error": result.error,
                **result.metrics
            })
        
        # Save to JSON
        with open(os.path.join(output_dir, "detailed_results.json"), 'w', encoding='utf-8') as f:
            json.dump(detailed_results, f, indent=2, ensure_ascii=False)
        
        # Save to CSV for easy analysis
        df = pd.DataFrame(detailed_results)
        df.to_csv(os.path.join(output_dir, "evaluation_results.csv"), index=False)
        
        # Save summary report
        report = self.generate_evaluation_report()
        with open(os.path.join(output_dir, "evaluation_report.json"), 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Evaluation results saved to {output_dir}")
        
        return report

async def main():
    """Run the evaluation."""
    evaluator = PathologyAgentEvaluator()
    
    try:
        # Test if the API is running
        async with httpx.AsyncClient() as client:
            response = await client.get(f"http://{HOST_IP}:8080/feedback/stats")
            logger.info("API is accessible")
    except Exception as e:
        logger.error(f"Cannot connect to API. Make sure the server is running: {e}")
        return
    
    # Run evaluation
    report = await evaluator.run_evaluation()
    
    # Save results
    evaluator.save_results()
    
    # Print summary
    print("\n" + "="*60)
    print("PATHOLOGY AI AGENT EVALUATION REPORT")
    print("="*60)
    
    summary = report["evaluation_summary"]
    print(f"Total Tests: {summary['total_tests']}")
    print(f"Success Rate: {summary['success_rate']}%")
    print(f"Average Execution Time: {summary['average_execution_time']}s")
    print(f"Average Quality Score: {summary['average_quality_score']}/10")
    
    print("\nTask Type Performance:")
    for task_type, perf in report["task_type_performance"].items():
        print(f"  {task_type}: {perf.get('success_rate', 0):.1f}% success, {perf.get('avg_quality', 0):.1f}/10 quality")
    
    if report["failed_cases"]:
        print(f"\nFailed Cases: {len(report['failed_cases'])}")
        for case in report["failed_cases"][:3]:  # Show first 3
            print(f"  - {case['query'][:50]}... ({case['error']})")
    
    print("\nDetailed results saved to data/evaluation/")
    print("="*60)

if __name__ == "__main__":
    asyncio.run(main())