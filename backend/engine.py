import time

from backend.model import BaseModel
from backend.state import TaskState, TaskStatus
from backend.retry import RetryPolicy, RetryStats


class ExecutionEngine:

    def __init__(
        self,
        model: BaseModel,
        max_retries: int = 3,
        base_delay: float = 1.0
    ):

        self.model = model

        self.max_retries = max_retries
        self.base_delay = base_delay

        self.retry_policy = RetryPolicy(
            max_retries=max_retries,
            base_delay=base_delay
        )

    def run(self, prompt: str) -> TaskState:

        task = TaskState(prompt=prompt)

        task.status = TaskStatus.RUNNING
        task.started_at = time.time()

        start = time.perf_counter()

        stats = RetryStats()

        try:

            task.result = self.retry_policy.execute(
                operation=lambda: self.model.generate(prompt),
                stats=stats
            )

            task.status = TaskStatus.COMPLETED
            task.error = None

        except Exception as e:

            task.status = TaskStatus.FAILED
            task.error = str(e)

        finally:

            task.attempts = stats.attempts
            task.retry_count = stats.retries

            task.completed_at = time.time()

            task.execution_time = (
                time.perf_counter() - start
            )

        return task