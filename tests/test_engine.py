import unittest
from unittest.mock import patch

from backend.model import (
    BaseModel,
    MockModel,
    FailingModel,
    FlakyModel,
    TransientModelError
)

from backend.engine import ExecutionEngine
from backend.state import TaskStatus


class AlwaysTransientModel(BaseModel):

    def generate(self, prompt: str) -> str:
        raise TransientModelError("Temporary failure")


class TestExecutionEngine(unittest.TestCase):

    def test_successful_execution(self):

        engine = ExecutionEngine(MockModel())
        task = engine.run("Hello")

        self.assertEqual(task.status, TaskStatus.COMPLETED)
        self.assertEqual(task.result, "Mock response for: Hello")
        self.assertEqual(task.attempts, 1)
        self.assertEqual(task.retry_count, 0)
        self.assertIsNone(task.error)

    def test_permanent_failure(self):

        engine = ExecutionEngine(FailingModel())
        task = engine.run("Hello")

        self.assertEqual(task.status, TaskStatus.FAILED)
        self.assertEqual(task.attempts, 1)
        self.assertEqual(task.retry_count, 0)
        self.assertIsNotNone(task.error)

    @patch("backend.engine.time.sleep")
    def test_transient_failure(self, mock_sleep):

        engine = ExecutionEngine(FlakyModel())
        task = engine.run("Hello")

        self.assertEqual(task.status, TaskStatus.COMPLETED)
        self.assertEqual(task.attempts, 3)
        self.assertEqual(task.retry_count, 2)
        self.assertIsNone(task.error)

        delays = [
            call.args[0]
            for call in mock_sleep.call_args_list
        ]

        self.assertEqual(delays, [1.0, 2.0])

    @patch("backend.engine.time.sleep")
    def test_retry_exhaustion(self, mock_sleep):

        engine = ExecutionEngine(
            AlwaysTransientModel(),
            max_retries=3
        )

        task = engine.run("Hello")

        self.assertEqual(task.status, TaskStatus.FAILED)
        self.assertEqual(task.attempts, 4)
        self.assertEqual(task.retry_count, 3)
        self.assertEqual(mock_sleep.call_count, 3)

    def test_execution_time(self):

        engine = ExecutionEngine(MockModel())
        task = engine.run("Hello")

        self.assertIsNotNone(task.execution_time)
        self.assertGreaterEqual(task.execution_time, 0)
        self.assertIsNotNone(task.completed_at)


if __name__ == "__main__":
    unittest.main()