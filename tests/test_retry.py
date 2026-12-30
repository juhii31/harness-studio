import unittest

from unittest.mock import Mock, patch, call

from backend.retry import RetryPolicy, RetryStats
from backend.model import TransientModelError

from backend.agent import Agent
from backend.agent_model import (
    ToolCall,
    FinalResponse
)

from backend.tool_registry import ToolRegistry
from backend.tools import multiply


class TestRetryPolicy(unittest.TestCase):

    def test_successful_execution(self):

        policy = RetryPolicy()
        stats = RetryStats()

        result = policy.execute(
            lambda: "Success",
            stats
        )

        self.assertEqual(result, "Success")
        self.assertEqual(stats.attempts, 1)
        self.assertEqual(stats.retries, 0)

    @patch("backend.retry.time.sleep")
    def test_transient_failure(self, mock_sleep):

        operation = Mock(side_effect=[
            TransientModelError("Failure 1"),
            TransientModelError("Failure 2"),
            "Success"
        ])

        policy = RetryPolicy()
        stats = RetryStats()

        result = policy.execute(operation, stats)

        self.assertEqual(result, "Success")
        self.assertEqual(stats.attempts, 3)
        self.assertEqual(stats.retries, 2)

        self.assertEqual(
            mock_sleep.call_args_list,
            [call(1.0), call(2.0)]
        )

    @patch("backend.retry.time.sleep")
    def test_permanent_failure(self, mock_sleep):

        operation = Mock(
            side_effect=ValueError("Invalid request")
        )

        policy = RetryPolicy()
        stats = RetryStats()

        with self.assertRaises(ValueError):

            policy.execute(operation, stats)

        self.assertEqual(stats.attempts, 1)
        self.assertEqual(stats.retries, 0)

        mock_sleep.assert_not_called()

    @patch("backend.retry.time.sleep")
    def test_retry_exhaustion(self, mock_sleep):

        operation = Mock(
            side_effect=TransientModelError(
                "Model unavailable"
            )
        )

        policy = RetryPolicy(max_retries=3)
        stats = RetryStats()

        with self.assertRaises(TransientModelError):

            policy.execute(operation, stats)

        self.assertEqual(stats.attempts, 4)
        self.assertEqual(stats.retries, 3)

        self.assertEqual(
            mock_sleep.call_args_list,
            [call(1.0), call(2.0), call(4.0)]
        )

    def test_invalid_configuration(self):

        with self.assertRaises(ValueError):

            RetryPolicy(max_retries=-1)

        with self.assertRaises(ValueError):

            RetryPolicy(base_delay=-1)

    @patch("backend.retry.time.sleep")
    def test_agent_does_not_repeat_tool(self, mock_sleep):

        model = Mock()

        model.generate.side_effect = [
            ToolCall(
                name="multiply",
                arguments={"a": 10, "b": 20}
            ),
            TransientModelError("Temporary failure"),
            TransientModelError("Temporary failure"),
            FinalResponse("The answer is 200")
        ]

        registry = ToolRegistry()

        registry.register(
            "multiply",
            "Multiply numbers",
            multiply
        )

        agent = Agent(model, registry)

        with patch.object(
            registry,
            "execute",
            wraps=registry.execute
        ) as mock_execute:

            result = agent.run("Multiply 10 and 20")

            mock_execute.assert_called_once_with(
                "multiply",
                a=10,
                b=20
            )

        self.assertEqual(result, "The answer is 200")

        self.assertEqual(agent.last_stats.attempts, 4)
        self.assertEqual(agent.last_stats.retries, 2)


if __name__ == "__main__":
    unittest.main()