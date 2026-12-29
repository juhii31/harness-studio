import time

from backend.model import BaseModel, TransientModelError
from backend.state import TaskState, TaskStatus


class ExecutionEngine:

    def __init__(
        self,
        model: BaseModel,
        max_retries: int = 3,
        base_delay: float = 1.0
    ):

        if max_retries < 0 or base_delay < 0:
            raise ValueError("Retry settings cannot be negative")

        self.model = model
        self.max_retries = max_retries
        self.base_delay = base_delay

    def run(self, prompt: str) -> TaskState:

        task = TaskState(prompt=prompt)

        task.status = TaskStatus.RUNNING
        task.started_at = time.time()

        start = time.perf_counter()

        try:

            for attempt in range(self.max_retries + 1):

                task.attempts += 1

                try:

                    task.result = self.model.generate(prompt)
                    task.status = TaskStatus.COMPLETED
                    task.error = None

                    break

                except TransientModelError as e:

                    task.error = str(e)

                    if attempt == self.max_retries:

                        task.status = TaskStatus.FAILED
                        break

                    delay = self.base_delay * (2 ** attempt)

                    print(f"Attempt {attempt + 1} failed")
                    print(f"Retrying in {delay} seconds")

                    time.sleep(delay)

                    task.retry_count += 1

                except Exception as e:

                    task.error = str(e)
                    task.status = TaskStatus.FAILED

                    break

        finally:

            task.completed_at = time.time()
            task.execution_time = time.perf_counter() - start

        return task