import json
import unittest

from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from backend.checkpoint import (
    Checkpoint,
    CheckpointManager
)

from backend.agent import Agent

from backend.agent_model import (
    MockAgentModel,
    ToolCall,
    FinalResponse
)

from backend.tool_registry import ToolRegistry
from backend.tools import multiply


class TestCheckpoint(unittest.TestCase):

    def setUp(self):

        self.temp_dir = TemporaryDirectory()

        self.addCleanup(
            self.temp_dir.cleanup
        )

        self.manager = CheckpointManager(
            self.temp_dir.name
        )

        self.registry = ToolRegistry()

        self.registry.register(
            "multiply",
            "Multiply numbers",
            multiply
        )

    def test_save_checkpoint(self):

        checkpoint = Checkpoint(step=1)

        self.manager.save(checkpoint)

        self.assertTrue(
            self.manager.exists(checkpoint.task_id)
        )

    def test_load_checkpoint(self):

        checkpoint = Checkpoint(
            step=5,
            messages=[
                {
                    "role": "user",
                    "content": "Hello"
                }
            ]
        )

        self.manager.save(checkpoint)

        restored = self.manager.load(
            checkpoint.task_id
        )

        self.assertEqual(restored.step, 5)

        self.assertEqual(
            restored.messages,
            checkpoint.messages
        )

    def test_missing_checkpoint(self):

        with self.assertRaises(FileNotFoundError):

            self.manager.load("missing-task")

    def test_delete_checkpoint(self):

        checkpoint = Checkpoint()

        self.manager.save(checkpoint)

        self.manager.delete(checkpoint.task_id)

        self.assertFalse(
            self.manager.exists(checkpoint.task_id)
        )

    def test_list_checkpoints(self):

        first = Checkpoint()
        second = Checkpoint()

        self.manager.save(first)
        self.manager.save(second)

        self.assertCountEqual(
            self.manager.list_checkpoints(),
            [first.task_id, second.task_id]
        )

    def test_checkpoint_update(self):

        checkpoint = Checkpoint(step=1)

        self.manager.save(checkpoint)

        checkpoint.step = 2

        self.manager.save(checkpoint)

        restored = self.manager.load(
            checkpoint.task_id
        )

        self.assertEqual(restored.step, 2)

    def test_invalid_task_id(self):

        with self.assertRaises(ValueError):

            self.manager.load("../invalid")

    def test_atomic_write_failure(self):

        checkpoint = Checkpoint(step=1)

        self.manager.save(checkpoint)

        checkpoint.step = 2

        with patch(
            "backend.checkpoint.os.replace",
            side_effect=OSError("Write failed")
        ):

            with self.assertRaises(OSError):

                self.manager.save(checkpoint)

        restored = self.manager.load(
            checkpoint.task_id
        )

        self.assertEqual(restored.step, 1)

    def test_resume_without_repeating_tool(self):

        model = Mock()

        model.generate.side_effect = [
            ToolCall(
                name="multiply",
                arguments={"a": 10, "b": 20}
            ),
            RuntimeError("Interrupted")
        ]

        agent = Agent(
            model,
            self.registry,
            checkpoint_manager=self.manager
        )

        with patch.object(
            self.registry,
            "execute",
            wraps=self.registry.execute
        ) as mock_execute:

            with self.assertRaises(RuntimeError):

                agent.run("Multiply 10 and 20")

            task_id = agent.last_task_id

            restored = self.manager.load(task_id)

            self.assertEqual(restored.step, 1)

            recovered_agent = Agent(
                MockAgentModel(),
                self.registry,
                checkpoint_manager=self.manager
            )

            result = recovered_agent.resume(task_id)

            self.assertEqual(
                result,
                "The answer is 200"
            )

            mock_execute.assert_called_once_with(
                "multiply",
                a=10,
                b=20
            )

        restored = self.manager.load(task_id)

        self.assertEqual(
            restored.status,
            "completed"
        )

    def test_resume_completed_task(self):

        checkpoint = Checkpoint(
            status="completed",
            result="Already completed",
            step=2
        )

        self.manager.save(checkpoint)

        model = Mock()

        agent = Agent(
            model,
            self.registry,
            checkpoint_manager=self.manager
        )

        result = agent.resume(checkpoint.task_id)

        self.assertEqual(
            result,
            "Already completed"
        )

        model.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()