from backend.model import MockModel, FailingModel, FlakyModel
from backend.engine import ExecutionEngine


def test_execution(model):

    engine = ExecutionEngine(
        model=model,
        max_retries=3,
        base_delay=1.0
    )

    task = engine.run("Explain machine learning")

    print("Model:", type(model).__name__)
    print("Task ID:", task.task_id)
    print("Status:", task.status.value)
    print("Attempts:", task.attempts)
    print("Retries:", task.retry_count)
    print("Result:", task.result)
    print("Error:", task.error)
    print(f"Execution Time: {task.execution_time:.8f} seconds")
    print("-" * 40)


if __name__ == "__main__":

    test_execution(MockModel())
    test_execution(FailingModel())
    test_execution(FlakyModel())