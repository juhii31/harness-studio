from backend.agent import Agent
from backend.agent_model import MockAgentModel
from backend.tool_registry import ToolRegistry
from backend.tools import add, multiply, word_count


registry = ToolRegistry()

registry.register("add", "Add two numbers", add)

registry.register(
    "multiply",
    "Multiply two numbers",
    multiply
)

registry.register(
    "word_count",
    "Count words in text",
    word_count
)

model = MockAgentModel()

agent = Agent(
    model=model,
    registry=registry,
    max_steps=10
)

result = agent.run(
    "What is 10 multiplied by 20?"
)

print("-" * 40)
print("Final response:", result)