import random

from dataclasses import dataclass
from uuid import uuid4


@dataclass
class Workload:

    workload_id: str
    prompt: str
    task_type: str
    document_count: int
    document_size_kb: float
    model_name: str
    available_tools: int
    max_steps: int
    max_retries: int
    base_delay: float


class WorkloadGenerator:

    def __init__(self, seed=42):

        self.random = random.Random(seed)

    def generate(self) -> Workload:

        task_type = self.random.choice([
            "calculation",
            "summarization",
            "analysis"
        ])

        model_name = self.random.choice([
            "simulated_small",
            "simulated_medium",
            "simulated_large"
        ])

        if task_type == "calculation":

            document_count = 0
            document_size_kb = 0.0

            a = self.random.randint(1, 1000)
            b = self.random.randint(1, 1000)

            prompt = f"Multiply {a} and {b}"

        elif task_type == "summarization":

            document_count = self.random.randint(1, 20)

            document_size_kb = round(
                document_count
                * self.random.uniform(5, 50),
                2
            )

            prompt = (
                f"Summarize {document_count} documents "
                f"with total size {document_size_kb} KB"
            )

        else:

            document_count = self.random.randint(5, 100)

            document_size_kb = round(
                document_count
                * self.random.uniform(10, 100),
                2
            )

            prompt = (
                f"Analyse {document_count} documents "
                f"with total size {document_size_kb} KB "
                "and identify important findings"
            )

        return Workload(
            workload_id=str(uuid4()),
            prompt=prompt,
            task_type=task_type,
            document_count=document_count,
            document_size_kb=document_size_kb,
            model_name=model_name,
            available_tools=self.random.randint(1, 3),
            max_steps=self.random.randint(4, 10),
            max_retries=self.random.randint(0, 3),
            base_delay=0.01
        )

    def generate_batch(self, count=100):

        if count < 1:
            raise ValueError("Count must be positive")

        return [
            self.generate()
            for _ in range(count)
        ]