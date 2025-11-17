import asyncio
import time
import statistics
from typing import List, Dict
import httpx
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

import dotenv
dotenv.load_dotenv()
HOST_IP = os.environ.get("HOST_IP", "localhost")

class PerformanceBenchmark:
    """Simple performance benchmark for the pathology agent."""
    
    def __init__(self, api_url: str = f"http://{HOST_IP}:8080"):
        self.api_url = api_url
        self.session_id = "benchmark_session"
    
    async def benchmark_query(self, query: str, num_runs: int = 3) -> Dict:
        """Benchmark a single query multiple times."""
        times = []
        responses = []
        errors = 0
        
        for i in range(num_runs):
            start_time = time.time()
            try:
                async with httpx.AsyncClient(timeout=120.0) as client:
                    data = {"query": query, "session_id": f"{self.session_id}_{i}"}
                    response = await client.post(f"{self.api_url}/chat", data=data)
                    response.raise_for_status()
                    
                    result = response.json()
                    response_text = result.get("response", "")
                    
                    end_time = time.time()
                    execution_time = end_time - start_time
                    
                    times.append(execution_time)
                    responses.append(len(response_text))
                    
            except Exception as e:
                logger.error(f"Error in run {i+1}: {e}")
                errors += 1
                times.append(120.0)  # Max timeout
                responses.append(0)
        
        return {
            "query": query,
            "runs": num_runs,
            "avg_time": statistics.mean(times),
            "min_time": min(times),
            "max_time": max(times),
            "std_dev": statistics.stdev(times) if len(times) > 1 else 0,
            "avg_response_length": statistics.mean(responses),
            "errors": errors,
            "success_rate": (num_runs - errors) / num_runs * 100
        }
    
    async def run_benchmark(self) -> List[Dict]:
        """Run benchmark on different query types."""
        test_queries = [
            "What is malaria?",
            "Create a quiz on tuberculosis with 3 questions",
            "Write a report on COVID-19 symptoms",
            "Patient has fever and headache. Diagnose.",
            "Hello, how are you?"
        ]
        
        results = []
        for query in test_queries:
            logger.info(f"Benchmarking: {query[:30]}...")
            result = await self.benchmark_query(query)
            results.append(result)
            
            print(f"Query: {query[:40]}...")
            print(f"  Avg Time: {result['avg_time']:.2f}s")
            print(f"  Success Rate: {result['success_rate']:.1f}%")
            print(f"  Avg Response Length: {result['avg_response_length']:.0f} chars")
            print()
        
        return results

async def main():
    benchmark = PerformanceBenchmark()
    results = await benchmark.run_benchmark()
    
    # Overall stats
    overall_avg_time = statistics.mean([r['avg_time'] for r in results])
    overall_success_rate = statistics.mean([r['success_rate'] for r in results])
    
    print("="*50)
    print("BENCHMARK SUMMARY")
    print("="*50)
    print(f"Overall Average Time: {overall_avg_time:.2f}s")
    print(f"Overall Success Rate: {overall_success_rate:.1f}%")
    print("="*50)

if __name__ == "__main__":
    asyncio.run(main())