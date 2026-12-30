import unittest

from backend.agent import Agent
from backend.agent_model import (
    BaseAgentModel,
    MockAgentModel,
    ToolCall,
    FinalResponse
)
from backend.tool_registry import ToolRegistry
from backend.tools import add, multiply, word_count


class DirectResponseModel(BaseAgentModel):

    def generate(self, messages, tools):
        return FinalResponse("Hello, user!")


class UnknownToolModel(BaseAgentModel):

    def generate(self, messages, tools):
        return ToolCall(
            name="unknown_tool",
            arguments={}
        )


class InvalidArgumentsModel(BaseAgentModel):

    def generate(self, messages, tools):
        return ToolCall(
            name="multiply",
            arguments={"a": 10}
        )


class InfiniteLoopModel(BaseAgentModel):

    def generate(self, messages, tools):
        return ToolCall(
            name="multiply",
            arguments={"a": 10, "b": 20}
        )


class InvalidResponseModel(BaseAgentModel):

    def generate(self, messages, tools):
        return None


class TestAgent(unittest.TestCase):

    def setUp(self):

        self.registry = ToolRegistry()

        self.registry.register(
            "add", "Add two numbers", add
        )

        self.registry.register(
            "multiply", "Multiply two numbers", multiply
        )

        self.registry.register(
            "word_count", "Count words", word_count
        )

    def test_successful_tool_execution(self):

        agent = Agent(MockAgentModel(), self.registry)

        result = agent.run("What is 10 multiplied by 20?")

        self.assertEqual(result, "The answer is 200")

    def test_direct_response(self):

        agent = Agent(DirectResponseModel(), self.registry)

        result = agent.run("Hello")

        self.assertEqual(result, "Hello, user!")

    def test_unknown_tool(self):

        agent = Agent(UnknownToolModel(), self.registry)

        with self.assertRaises(KeyError):
            agent.run("Execute unknown tool")

    def test_invalid_arguments(self):

        agent = Agent(
            InvalidArgumentsModel(),
            self.registry
        )

        with self.assertRaises(TypeError):
            agent.run("Multiply numbers")

    def test_max_steps_exceeded(self):

        agent = Agent(
            InfiniteLoopModel(),
            self.registry,
            max_steps=3
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Maximum agent steps exceeded"
        ):
            agent.run("Keep executing tools")

    def test_invalid_response(self):

        agent = Agent(
            InvalidResponseModel(),
            self.registry
        )

        with self.assertRaises(TypeError):
            agent.run("Hello")

    def test_invalid_step_limit(self):

        with self.assertRaises(ValueError):

            Agent(
                MockAgentModel(),
                self.registry,
                max_steps=0
            )


if __name__ == "__main__":
    unittest.main()