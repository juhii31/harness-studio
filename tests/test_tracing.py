import json
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory

from backend.tracing import ExecutionTracer
from backend.agent import Agent
from backend.agent_model import MockAgentModel
from backend.tool_registry import ToolRegistry
from backend.tools import multiply


class TestExecutionTracer(unittest.TestCase):

    def test_unique_trace_ids(self):

        tracer1 = ExecutionTracer()
        tracer2 = ExecutionTracer()

        self.assertNotEqual(
            tracer1.trace_id,
            tracer2.trace_id
        )

    def test_record_event(self):

        tracer = ExecutionTracer()

        event = tracer.record(
            "model_call",
            step=1
        )

        self.assertEqual(
            event.event,
            "model_call"
        )

        self.assertEqual(event.step, 1)

        self.assertEqual(
            len(tracer.events),
            1
        )

    def test_metadata(self):

        tracer = ExecutionTracer()

        event = tracer.record(
            "tool_execution",
            tool_name="multiply"
        )

        self.assertEqual(
            event.metadata["tool_name"],
            "multiply"
        )

    def test_unique_event_ids(self):

        tracer = ExecutionTracer()

        event1 = tracer.record("start")
        event2 = tracer.record("finish")

        self.assertNotEqual(
            event1.event_id,
            event2.event_id
        )

        self.assertEqual(
            event1.trace_id,
            event2.trace_id
        )

    def test_elapsed_time(self):

        tracer = ExecutionTracer()

        self.assertGreaterEqual(
            tracer.elapsed_ms(),
            0
        )

    def test_jsonl_persistence(self):

        tracer = ExecutionTracer()

        tracer.record("agent_started")
        tracer.record("agent_completed")

        with TemporaryDirectory() as directory:

            path = (
                Path(directory) / "traces.jsonl"
            )

            tracer.save(str(path))

            lines = path.read_text(
                encoding="utf-8"
            ).splitlines()

            self.assertEqual(len(lines), 2)

            record = json.loads(lines[0])

            self.assertEqual(
                record["event"],
                "agent_started"
            )

    def test_agent_success_trace(self):

        registry = ToolRegistry()

        registry.register(
            "multiply",
            "Multiply numbers",
            multiply
        )

        agent = Agent(
            MockAgentModel(),
            registry
        )

        result = agent.run("Multiply 10 and 20")

        self.assertEqual(
            result,
            "The answer is 200"
        )

        events = agent.last_trace.events

        event_names = [
            event.event
            for event in events
        ]

        self.assertEqual(
            event_names,
            [
                "agent_started",
                "model_call",
                "tool_execution",
                "model_call",
                "agent_completed"
            ]
        )

    def test_agent_failure_trace(self):

        registry = ToolRegistry()

        agent = Agent(
            MockAgentModel(),
            registry
        )

        with self.assertRaises(KeyError):

            agent.run("Multiply 10 and 20")

        events = agent.last_trace.events

        self.assertEqual(
            events[-2].event,
            "tool_execution"
        )

        self.assertEqual(
            events[-2].status,
            "failed"
        )

        self.assertEqual(
            events[-1].event,
            "agent_failed"
        )

        self.assertEqual(
            events[-1].status,
            "failed"
        )


if __name__ == "__main__":
    unittest.main()